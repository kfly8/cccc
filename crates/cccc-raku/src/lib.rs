//! Raku adapter: parses source with [mutsu] (a Raku implementation in Rust)
//! and lowers its RakuAST tree into the language-agnostic [`cccc_core::ir`].
//!
//! mutsu's parser crate, `mutsu-syntax`, builds the source-faithful RakuAST
//! tree that `Str.AST` builds, without executing anything (no `BEGIN` phaser
//! runs, no `use`d module is loaded), its nodes named after Rakudo's
//! own class names. This crate walks that tree in place (`Parsed::tree`),
//! matching nodes by their Rakudo class names, so it depends on the RakuAST
//! schema rather than on mutsu's internal AST.
//!
//! This crate contains **no scoring logic** — it only recognizes the constructs
//! the engine cares about and emits the matching IR nodes. All complexity rules
//! live in [`cccc_core::engine`].
//!
//! ## Raku-to-IR mapping notes
//!
//! - `sub` / `method` / `submethod` (incl. `multi`) → [`Node::Function`]
//!   (`"sub"` / `"method"` / `"submethod"`; an anonymous sub is `<anon>`). A
//!   block or pointy block in expression position (an argument such as
//!   `.map: -> $x { }`, or `my &f = { }`) is its own `"block"` unit named
//!   `<block>`, mirroring Ruby blocks. A block that is a statement's body (`for
//!   … -> $i { }`, `if … { }`, a bare block, `try { }`) is transparent.
//!   `token` / `rule` / `regex` declarations are not reported.
//! - `if` / `elsif` / `else`, `unless`, `with` / `orwith` / `without` →
//!   [`Node::Branch`] (`elsif` / `orwith` chain as a nested `Branch` so they
//!   score flat). Statement modifiers (`EXPR if COND`, `unless`, `with`,
//!   `without`, `when`) are a `Branch` with no `else`. `?? !!` →
//!   [`Node::Conditional`].
//! - `for` / `while` / `until` / `loop` / `repeat`, and the `for` / `while` /
//!   `until` modifiers → [`Node::Loop`].
//! - `given` / `when` / `default` → [`Node::Switch`] (`default` is the
//!   non-decision arm). A standalone topicalizer adds nothing. A `when` outside a `given` (topicalized by `for`, say)
//!   is a `Branch`.
//! - `CATCH` / `CONTROL` / `QUIT` → one [`Node::Catch`] per `when` / `default` clause
//!   in it (each is a handler, like a `catch` clause), or one for the whole
//!   phaser when it has none. `try` scores at the surrounding level.
//! - `&&` / `and`, `||` / `or` → folded [`Node::Logical`]; `//` and `orelse`
//!   (and `notandthen`) → `Coalesce`; `andthen` → `And`. `^^` / `xor` and the
//!   assignment forms (`||=`, `//=`) add nothing.
//! - `.?method` → [`Node::NullGuard`].
//! - labelled `next` / `last` / `redo` → [`Node::Jump`] `{ labeled: true }`.
//! - calls → [`Node::Call`] for recursion detection: `f()`, `f arg`,
//!   and `$obj.f` match in their own namespaces. `samewith` calls the enclosing
//!   routine again, so it yields that routine's name. `callsame` and friends
//!   dispatch to the next candidate, never the same one, and yield nothing.
//!
//! [mutsu]: https://github.com/tokuhirom/mutsu
//! [`Node::Function`]: cccc_core::ir::Node::Function
//! [`Node::Branch`]: cccc_core::ir::Node::Branch
//! [`Node::Conditional`]: cccc_core::ir::Node::Conditional
//! [`Node::Loop`]: cccc_core::ir::Node::Loop
//! [`Node::Switch`]: cccc_core::ir::Node::Switch
//! [`Node::Catch`]: cccc_core::ir::Node::Catch
//! [`Node::Logical`]: cccc_core::ir::Node::Logical
//! [`Node::NullGuard`]: cccc_core::ir::Node::NullGuard
//! [`Node::Jump`]: cccc_core::ir::Node::Jump
//! [`Node::Call`]: cccc_core::ir::Node::Call

use std::path::Path;

use cccc_core::guard;
use cccc_core::ir::{LogicalOp, Node, SwitchCase};
use cccc_core::report::FileReport;
use mutsu_syntax::core_infix_names::rakudo_declares_infix;
use mutsu_syntax::rakuast::{origin::origin_of, unit_source::LINE_ATTR};
use mutsu_syntax::{
    Diagnostic, Item, ItemView, RakuAstField, RakuAstFieldValue as Value, RakuAstNode,
};

/// File extensions analyzed by default (when `--ext` is not given): the ones
/// Raku recommends and the older Raku-only ones. The historic `.t`, `.pl`
/// and `.pm` are left to Perl; routing them here also means taking them from
/// Perl (`--ext perl=pl,pm --ext raku=…,t`), since an extension goes to the
/// language registered first.
pub const DEFAULT_EXTS: &[&str] = &["raku", "rakumod", "rakutest", "p6", "pm6", "pl6", "t6"];

/// Parse `source` and produce its [`FileReport`], scoring via the core engine.
pub fn analyze_source(path: &Path, source: &str) -> FileReport {
    guard::analyze(path, source, to_ir)
}

/// Skip a delimited Pod block, a paragraph (including =for and abbreviated
/// forms), or the rest of the file after =finish. Resume code after =end.
fn after_pod(input: &str) -> &str {
    let mut lines = input.split_inclusive('\n');
    let first = lines.next().unwrap_or_default();
    let directive = first.split_whitespace().next();
    let mut depth = match directive {
        Some("=finish") => return "",
        Some("=begin") => 1,
        Some("=end") => return &input[first.len()..],
        _ => 0,
    };
    let mut offset = first.len();
    for line in lines {
        let trimmed = line.trim_start();
        if depth == 0 && (trimmed.is_empty() || trimmed.starts_with('=')) {
            break;
        }
        offset += line.len();
        match trimmed.split_whitespace().next() {
            Some("=begin") => depth += 1,
            Some("=end") => {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
    }
    &input[offset..]
}

fn after_comment(input: &str) -> &str {
    mutsu_syntax::source_comments::skip_bracketed_comment(input)
        .unwrap_or_else(|| input.find('\n').map_or("", |i| &input[i..]))
}

/// Return the contents and remainder, respecting escapes and repeated
/// paired delimiters (e.g. <<...>>). An unmatched opener may be an operator.
fn quote(input: &str) -> Option<(&str, &str)> {
    let open = input.chars().next()?;
    let close = mutsu_syntax::source_comments::matching_bracket(open).unwrap_or(open);
    let width = if open == close {
        1
    } else {
        input.chars().take_while(|&c| c == open).count()
    };
    let body = &input[width * open.len_utf8()..];
    let mut chars = body.chars();
    let mut depth = 1;
    let mut previous = None;
    let mut run = 0;
    while let Some(c) = chars.next() {
        if c == '\\' {
            chars.next();
            run = 0;
            continue;
        }
        run = if previous == Some(c) { run + 1 } else { 1 };
        previous = Some(c);
        if run < width || (c != open && c != close) {
            continue;
        }
        run = 0;
        if c == close {
            depth -= 1;
            if depth == 0 {
                let rest = chars.as_str();
                let end = body.len() - rest.len() - width * close.len_utf8();
                return Some((&body[..end], rest));
            }
        } else {
            depth += 1;
        }
    }
    None
}

fn after_named_quote<'a>(
    word: &str,
    input: &'a str,
    heredocs: &mut Vec<&'a str>,
) -> Option<&'a str> {
    if !matches!(
        word,
        "q" | "qq" | "Q" | "qw" | "qx" | "qww" | "qqw" | "qqww" | "qqx" | "rx" | "m" | "s" | "tr"
    ) {
        return None;
    }
    let mut delimiter = input.trim_start();
    let mut heredoc = false;
    while let Some(adverb) = delimiter.strip_prefix(':') {
        let tail = adverb.trim_start_matches(char::is_alphanumeric);
        if tail.len() == adverb.len() {
            return None;
        }
        heredoc |= &adverb[..adverb.len() - tail.len()] == "to";
        delimiter = tail.trim_start();
    }
    let open = delimiter.chars().next()?;
    if open.is_alphanumeric() || matches!(open, '_' | '=' | ';' | ',' | ')' | '}' | ']') {
        return None;
    }
    let (content, rest) = quote(delimiter)?;
    if heredoc {
        heredocs.push(content);
    } else if matches!(word, "s" | "tr") {
        // s/a/b/ shares the middle slash. s{a} = EXPR has a code RHS.
        let second = if mutsu_syntax::source_comments::matching_bracket(open).is_none() {
            &delimiter[delimiter.len() - rest.len() - open.len_utf8()..]
        } else if word == "s" && rest.trim_start().starts_with('=') {
            return Some(rest);
        } else {
            rest.trim_start()
        };
        return quote(second).map(|(_, tail)| tail);
    }
    Some(rest)
}

fn after_identifier(mut rest: &str) -> &str {
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_alphanumeric() || c == '_');
        if let Some(tail) = rest.strip_prefix(['\'', '-'])
            && tail.starts_with(char::is_alphanumeric)
        {
            rest = tail;
        } else {
            return rest;
        }
    }
}

/// Match the longest core operator, including set operators like (elem).
fn symbolic_infix(input: &str) -> Option<&str> {
    input
        .char_indices()
        .take("(cont)".len())
        .map(|(i, c)| &input[..i + c.len_utf8()])
        .filter(|op| rakudo_declares_infix(op))
        .last()
}

// Workaround for https://github.com/tokuhirom/mutsu/issues/22627:
// mutsu-syntax's parse() overflows the stack on a long infix chain and
// aborts the process. Remove this pre-parse guard (and the larger stack)
// once parse() returns a diagnostic instead.
//
// With the pinned parser on arm64 macOS (release), an assigned chain
// of +, -, *, ~, div or x overflows at 9,781 terms on 256 MiB and
// 19,564 on 512 MiB. Leave room for different frames and enclosing
// syntax while allowing the parser's own depth diagnostic at 1,017.
const PARSE_STACK: usize = 512 << 20;
const INFIX_CHAIN_LIMIT: usize = 12_000;

/// Count operators at one expression level, preserving the outer chain
/// across grouped operands. Sigilled names cannot introduce quote forms.
fn excessive_chain(source: &str, limit: usize) -> bool {
    if source.len() < limit {
        return false;
    }
    let mut rest = source;
    let mut groups = Vec::new();
    let mut heredocs: Vec<&str> = Vec::new();
    let mut count = 0;
    let mut term = false;
    let mut line_start = true;
    let mut declarator = false;
    while let Some(c) = rest.chars().next() {
        let input = rest;
        rest = &rest[c.len_utf8()..];
        if c.is_whitespace() {
            if c == '\n' {
                line_start = true;
                for marker in heredocs.drain(..) {
                    for line in rest.split_inclusive('\n') {
                        rest = &rest[line.len()..];
                        if line.trim() == marker {
                            break;
                        }
                    }
                }
            }
            continue;
        }
        if line_start && c == '=' && rest.starts_with(char::is_alphabetic) {
            rest = after_pod(input);
            continue;
        }
        line_start = false;
        let declaration_name = std::mem::take(&mut declarator);
        match c {
            '#' => rest = after_comment(input),
            '\'' | '"' | '‘' | '“' | '｢' | '«' | '/' | '<'
                if (!matches!(c, '/' | '<') || !term)
                    && let Some((_, tail)) = quote(input) =>
            {
                rest = tail;
                term = true;
            }
            '(' if term && let Some(op) = symbolic_infix(input) => {
                rest = &input[op.len()..];
                count += 1;
                term = false;
            }
            '(' | '[' | '{' => {
                groups.push(count);
                count = 0;
                term = false;
            }
            ')' | ']' | '}' => {
                count = groups.pop().unwrap_or_default();
                term = true;
            }
            ';' | ',' => {
                count = 0;
                term = false;
            }
            '+' | '-' if rest.starts_with(c) => rest = &rest[1..],
            '$' | '@' | '%' | '&' if rest.starts_with(|c: char| c.is_alphabetic() || c == '_') => {
                rest = after_identifier(rest);
                term = true;
            }
            c if c.is_alphabetic() || c == '_' => {
                rest = after_identifier(rest);
                let word = &input[..input.len() - rest.len()];
                declarator = matches!(word, "sub" | "method" | "submethod");
                if !declaration_name
                    && let Some(tail) = after_named_quote(word, rest, &mut heredocs)
                {
                    rest = tail;
                    term = true;
                } else if term
                    && (rakudo_declares_infix(word)
                        || matches!(word, "ff" | "fff" | "cross" | "zip"))
                {
                    count += 1;
                    term = false;
                } else {
                    term = !matches!(
                        word,
                        "if" | "unless"
                            | "for"
                            | "while"
                            | "return"
                            | "say"
                            | "print"
                            | "given"
                            | "when"
                    );
                }
            }
            c if c.is_numeric() => {
                rest = rest.trim_start_matches(char::is_numeric);
                term = true;
            }
            _ => {
                if let Some(op) = symbolic_infix(input) {
                    rest = &input[op.len()..];
                    if rest.starts_with('=') && !op.ends_with('=') {
                        // Compound assignment terminates the left expression.
                        rest = &rest[1..];
                        count = 0;
                    } else if term {
                        count += 1;
                    }
                    term = false;
                } else if c != '.' {
                    term = false;
                }
            }
        }
        if count >= limit {
            return true;
        }
    }
    false
}

/// Parse `source` and lower it to the complexity IR, returning the unit-level
/// nodes plus any parse-error messages. When mutsu cannot parse a statement it
/// skips it and the rest is still lowered.
pub fn to_ir(_path: &Path, source: &str) -> (Vec<Node>, Vec<String>) {
    if excessive_chain(source, INFIX_CHAIN_LIMIT) {
        return (
            Vec::new(),
            vec![format!(
                "infix chain reached {INFIX_CHAIN_LIMIT} operators; file skipped"
            )],
        );
    }
    // Keep parsing, traversal and destruction of the recursive AST on
    // the same stack. Only the IR crosses the thread boundary.
    std::thread::scope(|scope| {
        match std::thread::Builder::new()
            .stack_size(PARSE_STACK)
            .spawn_scoped(scope, || {
                mutsu_syntax::arm_stack_guard(PARSE_STACK - (8 << 20));
                parse_to_ir(source)
            }) {
            Ok(worker) => worker
                .join()
                .unwrap_or_else(|err| std::panic::resume_unwind(err)),
            Err(err) => (Vec::new(), vec![format!("cannot start Raku parser: {err}")]),
        }
    })
}

fn parse_to_ir(source: &str) -> (Vec<Node>, Vec<String>) {
    let parsed = mutsu_syntax::parse(source, &mutsu_syntax::ParseOptions::default());
    let errors = parsed.diagnostics.iter().map(error_message).collect();
    let mut builder = Builder::default();
    builder.stack.push(Vec::new());
    if let Some(tree) = parsed.tree() {
        builder.unit_line = unit_declaration_line(tree, source);
        builder.visit(tree);
    }
    (builder.stack.pop().unwrap_or_default(), errors)
}

fn error_message(err: &Diagnostic) -> String {
    let msg = err.message.lines().next().unwrap_or("parse error");
    match err.line {
        Some(line) => format!("syntax error at line {line}: {msg}"),
        None => format!("syntax error: {msg}"),
    }
}

/// The class of a RakuAST node without its `RakuAST::` prefix.
fn class(node: &RakuAstNode) -> &'static str {
    let name = node.class.printed_name();
    name.strip_prefix("RakuAST::").unwrap_or(name)
}

/// The 1-based line a node was read from, when it records one.
fn line_of(node: &RakuAstNode) -> Option<u32> {
    let origin = origin_of(node)?;
    let line = match origin.view() {
        ItemView::Int(line) => Some(line),
        _ => origin.attr_int(LINE_ATTR),
    }?;
    u32::try_from(line).ok()
}

/// Fields mutsu keeps for its own use, beyond the ones Rakudo's RakuAST has.
/// Its printed tree (`.AST.raku`) leaves them out. Some hold a copy of code
/// that is also in a shown field, so walking them would score that code twice
/// (see [`is_implicit_will_build`] for one such copy). Each entry is a
/// (class, field) pair, found by diffing the reports against those of the
/// printed tree on mutsu's bundled modules and roast: mutsu-syntax has no
/// public way to ask for the shown fields only.
const HIDDEN_FIELDS: &[(&str, &str)] = &[
    ("Parameter", "array-shape"),
    ("ParameterTarget::Var", "declaration"),
    ("Regex::Interpolation", "source-alias"),
    ("Sub", "source-signature-alternates"),
    ("Type::Enum", "implicit-traits"),
    ("VarDeclaration::Signature", "attribute-group-members"),
];

/// The fields of `node` that its printed RakuAST shows.
fn shown_fields(node: &RakuAstNode) -> impl Iterator<Item = &RakuAstField> {
    let class = class(node);
    node.fields.iter().filter(move |f| {
        !f.name
            .is_some_and(|name| HIDDEN_FIELDS.contains(&(class, name)))
    })
}

/// Whether `item`, held by `parent`'s `traits`, is the implicit `will build`
/// trait mutsu adds to an attribute with a default. It carries a copy of the
/// `initializer`, which is walked already: without this check,
/// `has $.x = $a // $b` would score its `//` twice.
fn is_implicit_will_build(parent: &RakuAstNode, field: &RakuAstField, item: &Item) -> bool {
    field.name == Some("traits")
        && class(parent).starts_with("VarDeclaration::")
        && field_node(parent, "initializer").is_some()
        && item
            .node_of()
            .is_some_and(|trait_| class(trait_) == "Trait::WillBuild")
}

/// The items a field holds: its value, or each element of a list.
fn items(value: &Value) -> &[Item] {
    match value {
        Value::Node(item) => std::slice::from_ref(item),
        Value::List(items) => items,
        Value::Adverb(_) => &[],
    }
}

/// The value of the named field `name`.
fn field<'a>(node: &'a RakuAstNode, name: &str) -> Option<&'a Value> {
    node.fields
        .iter()
        .find(|f| f.name == Some(name))
        .map(|f| &f.value)
}

/// The node in the named field `name`.
fn field_node<'a>(node: &'a RakuAstNode, name: &str) -> Option<&'a RakuAstNode> {
    match field(node, name)? {
        Value::Node(item) => item.node_of(),
        _ => None,
    }
}

/// The string in the named field `name`.
fn field_str<'a>(node: &'a RakuAstNode, name: &str) -> Option<&'a str> {
    match field(node, name)? {
        Value::Node(item) => item.as_str(),
        _ => None,
    }
}

/// Whether a routine is a private method (`method !f`).
fn is_private(node: &RakuAstNode) -> bool {
    matches!(field(node, "private"), Some(Value::Node(item)) if matches!(item.view(), ItemView::Bool(true)))
}

/// The items of the positional (unnamed) fields.
fn positional(node: &RakuAstNode) -> impl DoubleEndedIterator<Item = &Item> {
    node.fields
        .iter()
        .filter(|f| f.name.is_none())
        .flat_map(|f| items(&f.value))
}

/// The nodes held by the named field `name`, a list or a single node.
fn field_nodes<'a>(node: &'a RakuAstNode, name: &str) -> Vec<&'a RakuAstNode> {
    field(node, name)
        .map(items)
        .unwrap_or_default()
        .iter()
        .filter_map(Item::node_of)
        .collect()
}

/// The text of a `RakuAST::Name`: its identifier parts joined by `::`. A name
/// holds one identifier string, or `parts`, each a `Name::Part::Simple`.
fn name_text(node: &RakuAstNode) -> Option<String> {
    let parts: Vec<&str> = positional(node)
        .chain(field(node, "parts").map(items).unwrap_or_default())
        .filter_map(|part| match part.node_of() {
            Some(part) if class(part) == "Name::Part::Simple" => {
                positional(part).find_map(Item::as_str)
            }
            Some(_) => None,
            None => part.as_str(),
        })
        .collect();
    if parts.is_empty() {
        return None;
    }
    let mut name = parts.join("::");
    if let [pair] = field_nodes(node, "colonpairs").as_slice()
        && let Some(symbol) = quoted_name(pair)
    {
        name.push_str(&format!(":<{symbol}>"));
    }
    Some(name)
}

/// A quoted method name is static only when the entire string is literal.
fn quoted_name(node: &RakuAstNode) -> Option<String> {
    let [segment] = items(field(node, "segments")?) else {
        return None;
    };
    let literal = segment.node_of()?;
    if class(literal) != "StrLiteral" {
        return None;
    }
    positional(literal).next()?.as_str().map(str::to_owned)
}

/// A semicolon MAIN absorbs the rest of the unit. mutsu omits its
/// origin, so advance from the preceding statement's end (a character
/// offset) over terminators and trivia to the start of the declaration.
fn unit_declaration_line(tree: &RakuAstNode, source: &str) -> u32 {
    let mut stmts = positional(tree).filter_map(Item::node_of).rev();
    let Some(last) = stmts.next() else { return 1 };
    if line_of(last).is_some() || field_node(last, "expression").is_none_or(|n| class(n) != "Sub") {
        return 1;
    }
    let end = stmts
        .find_map(|stmt| origin_of(stmt)?.attr_int("to"))
        .unwrap_or(0);
    let at = source
        .char_indices()
        .nth(end as usize)
        .map_or(source.len(), |(i, _)| i);
    let mut rest = source[at..].trim_start_matches('\u{feff}');
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ';');
        if rest.starts_with('#') {
            rest = after_comment(rest);
        } else if rest.starts_with('=') {
            rest = after_pod(rest);
        } else {
            break;
        }
    }
    source[..source.len() - rest.len()]
        .bytes()
        .filter(|&c| c == b'\n')
        .count() as u32
        + 1
}

fn returns_whatever(node: &RakuAstNode) -> bool {
    let signature = field_node(node, "signature").and_then(|s| field_node(s, "returns"));
    let traits = field_nodes(node, "traits")
        .into_iter()
        .filter(|t| class(t) == "Trait::Returns")
        .filter_map(|t| positional(t).next()?.node_of());
    signature.into_iter().chain(traits).any(|ty| {
        class(ty) == "Type::Simple"
            && positional(ty)
                .next()
                .and_then(Item::node_of)
                .and_then(name_text)
                .as_deref()
                == Some("Whatever")
    })
}

/// A block's statements: `Block` → `Blockoid` → `StatementList` → statements.
fn statements(node: &RakuAstNode) -> Vec<&RakuAstNode> {
    match class(node) {
        "StatementList" => positional(node).filter_map(Item::node_of).collect(),
        "Block" | "PointyBlock" | "Blockoid" => node
            .fields
            .iter()
            .flat_map(|f| items(&f.value))
            .filter_map(Item::node_of)
            .filter(|n| matches!(class(n), "Blockoid" | "StatementList"))
            .flat_map(statements)
            .collect(),
        _ => Vec::new(),
    }
}

/// Peel only single, unmodified expressions so folding cannot skip other code.
fn unparenthesized(mut node: &RakuAstNode) -> Option<&RakuAstNode> {
    while class(node) == "Circumfix::Parentheses" {
        let list = positional(node).next()?.node_of()?;
        let mut entries = positional(list);
        let stmt = entries.next()?.node_of()?;
        if class(list) != "SemiList"
            || entries.next().is_some()
            || class(stmt) != "Statement::Expression"
            || stmt.fields.len() != 1
        {
            return None;
        }
        node = field_node(stmt, "expression")?;
    }
    Some(node)
}

fn logical_op(infix: &RakuAstNode) -> Option<LogicalOp> {
    if class(infix) != "Infix" {
        return None;
    }
    match positional(infix).next()?.as_str()? {
        "&&" | "and" | "andthen" => Some(LogicalOp::And),
        "||" | "or" => Some(LogicalOp::Or),
        "//" | "orelse" | "notandthen" => Some(LogicalOp::Coalesce),
        _ => None,
    }
}

/// The logical operator an `ApplyInfix` / `ApplyListInfix` applies, if any.
fn applied_logical(node: &RakuAstNode) -> Option<LogicalOp> {
    match class(node) {
        "ApplyInfix" | "ApplyListInfix" => logical_op(field_node(node, "infix")?),
        _ => None,
    }
}

/// The operands of an `ApplyInfix` (`left`, `right`) or `ApplyListInfix`
/// (`operands`).
fn operands(node: &RakuAstNode) -> Vec<&Item> {
    let names: &[&str] = if class(node) == "ApplyInfix" {
        &["left", "right"]
    } else {
        &["operands"]
    };
    names
        .iter()
        .filter_map(|n| field(node, n))
        .flat_map(items)
        .collect()
}

fn is_arm(stmt: &RakuAstNode) -> bool {
    matches!(class(stmt), "Statement::When" | "Statement::Default")
        || field_node(stmt, "condition-modifier")
            .is_some_and(|m| class(m) == "StatementModifier::When")
}

/// What holds a node being visited: it decides whether a block there is a
/// statement's body (transparent) or a closure value (its own unit).
#[derive(Clone, Copy)]
enum Parent<'a> {
    None,
    /// A routine, pointy block or statement modifier owns this body.
    Body,
    Node(&'a RakuAstNode),
}

#[derive(Default)]
struct Builder {
    unit_line: u32,
    labels: Vec<String>,
    /// Collector stack; `stack.last_mut()` receives emitted nodes.
    stack: Vec<Vec<Node>>,
    /// Current unit name and kind. WhateverCode hides the enclosing unit.
    current: Option<(String, &'static str)>,
    /// The line of the nearest placed ancestor, for nodes without one.
    line: u32,
}

impl Builder {
    fn emit(&mut self, node: Node) {
        self.stack.last_mut().expect("collector").push(node);
    }

    fn collect(&mut self, f: impl FnOnce(&mut Self)) -> Vec<Node> {
        self.stack.push(Vec::new());
        f(self);
        self.stack.pop().expect("collector")
    }

    fn collect_node(&mut self, node: Option<&RakuAstNode>) -> Vec<Node> {
        self.collect(|b| {
            if let Some(node) = node {
                b.visit(node);
            }
        })
    }

    /// Visit every field value of `node`.
    fn visit_fields(&mut self, node: &RakuAstNode) {
        for f in shown_fields(node) {
            for item in items(&f.value) {
                if !is_implicit_will_build(node, f, item) {
                    self.visit_item(item, Parent::Node(node));
                }
            }
        }
    }

    fn visit_value(&mut self, value: &Value, parent: Parent) {
        for item in items(value) {
            self.visit_item(item, parent);
        }
    }

    fn visit_item(&mut self, item: &Item, parent: Parent) {
        if let Some(node) = item.node_of() {
            self.visit_in(node, parent);
            return;
        }
        // A pair is a Pod block's `config` entry, with no code to score; any
        // other leaf is a literal.
        if let ItemView::List(items) = item.view() {
            for item in items {
                self.visit_item(item, parent);
            }
        }
    }

    fn visit(&mut self, node: &RakuAstNode) {
        self.visit_in(node, Parent::None);
    }

    /// Visit `node`, held by `parent`.
    fn visit_in(&mut self, node: &RakuAstNode, parent: Parent) {
        let saved = self.line;
        if let Some(line) = line_of(node) {
            self.line = line;
        }
        let depth = self.labels.len();
        for label in field_nodes(node, "labels") {
            if let Some(name) = positional(label).find_map(Item::as_str) {
                self.labels.push(name.to_owned());
            }
        }
        if field(node, "thunk").is_some() {
            let outer = self.current.take();
            self.lower(node, parent);
            self.current = outer;
        } else {
            self.lower(node, parent);
        }
        self.labels.truncate(depth);
        self.line = saved;
    }

    /// Visit a block that is a statement's body: its statements score at the
    /// surrounding level, not as a closure.
    fn visit_body(&mut self, body: &RakuAstNode) {
        match class(body) {
            "Block" | "PointyBlock" => self.visit_fields(body),
            _ => self.visit(body),
        }
    }

    fn collect_body(&mut self, body: Option<&RakuAstNode>) -> Vec<Node> {
        self.collect(|b| {
            if let Some(body) = body {
                b.visit_body(body);
            }
        })
    }

    fn lower(&mut self, node: &RakuAstNode, parent: Parent) {
        match class(node) {
            "Sub" | "Method" | "Submethod" => self.routine(node),
            "Block" | "PointyBlock" => {
                if is_body_parent(parent, class(node)) {
                    self.visit_fields(node);
                } else {
                    self.unit("<block>".into(), "block", node);
                }
            }
            "TokenDeclaration" | "RuleDeclaration" | "RegexDeclaration" => {}
            "Statement::If" | "Statement::Unless" | "Statement::With" | "Statement::Without" => {
                let branch = self.branch(node);
                self.emit(branch);
            }
            "Statement::When" => {
                let test = self.collect_node(field_node(node, "condition"));
                let then = self.collect_body(field_node(node, "body"));
                self.emit(Node::Branch {
                    test,
                    then,
                    alternate: None,
                });
            }
            "Statement::Default" => {
                let body = self.collect_body(field_node(node, "body"));
                self.emit(Node::Group(body));
            }
            "Statement::For"
            | "Statement::Loop"
            | "Statement::Loop::While"
            | "Statement::Loop::Until"
            | "Statement::Loop::RepeatWhile"
            | "Statement::Loop::RepeatUntil" => {
                let body = self.collect(|b| b.visit_fields(node));
                self.emit(Node::Loop { body });
            }
            "Statement::Given" => self.given(node),
            "Statement::Catch" | "Statement::Control" => {
                if let Some(body) = field_node(node, "body") {
                    self.catch(body);
                }
            }
            "StatementPrefix::Phaser::Quit" => {
                if let Some(body) = positional(node).next().and_then(Item::node_of) {
                    self.catch(body);
                }
            }
            "Statement::Expression" => self.statement(node, parent, false),
            "Ternary" => {
                let test = self.collect_node(field_node(node, "condition"));
                let then = self.collect_node(field_node(node, "then"));
                let alternate = self.collect_node(field_node(node, "else"));
                self.emit(Node::Conditional {
                    test,
                    then,
                    alternate,
                });
            }
            "ApplyInfix" | "ApplyListInfix" => match applied_logical(node) {
                Some(op) => {
                    let mut runs = Vec::new();
                    self.fold(node, op, &mut runs);
                    self.emit(Node::Logical { op, operands: runs });
                }
                None => self.visit_fields(node),
            },
            "Infix" | "Prefix" | "Postfix" => {
                if let Some((name, "sub")) = &self.current
                    && name.contains(":<")
                    && let Some(symbol) = field_str(node, "operator")
                        .or_else(|| positional(node).find_map(Item::as_str))
                {
                    self.named_call(
                        format!("{}:<{symbol}>", class(node).to_ascii_lowercase()),
                        false,
                    );
                }
                self.visit_fields(node);
            }
            "Var::Attribute::Public" => {
                if let Some((_, name)) = field_str(node, "name").and_then(|v| v.split_once('.')) {
                    self.named_call(name.to_owned(), true);
                }
                self.visit_fields(node);
            }
            "ApplyPostfix" | "Term::TopicCall" => {
                let call = if class(node) == "Term::TopicCall" {
                    positional(node).next().and_then(Item::node_of)
                } else {
                    field_node(node, "postfix")
                };
                let call = match call {
                    Some(p) if class(p) == "MetaPostfix::Hyper" => {
                        positional(p).next().and_then(Item::node_of)
                    }
                    other => other,
                };
                if call.is_some_and(|p| class(p) == "Call::Term") {
                    self.code_call(field_node(node, "operand"));
                }
                if call.is_some_and(|p| field_str(p, "dispatch") == Some(".?")) {
                    let body = self.collect(|b| b.visit_fields(node));
                    self.emit(Node::NullGuard { body });
                } else {
                    self.visit_fields(node);
                }
            }
            "Call::Name" | "Call::Name::WithoutParentheses" => self.call(node),
            "Call::BlockMethod" => {
                self.code_call(field_node(node, "block"));
                self.visit_fields(node);
            }
            "Call::Method"
            | "Call::PrivateMethod"
            | "Call::NameAsMethod"
            | "Call::QuotedMethod" => {
                let name = field_node(node, "name").and_then(|name| {
                    if class(node) == "Call::QuotedMethod" {
                        quoted_name(name)
                    } else {
                        name_text(name)
                    }
                });
                if let Some(mut callee) = name.filter(|name| !name.contains("::")) {
                    if class(node) == "Call::PrivateMethod"
                        || field_str(node, "dispatch") == Some("!")
                    {
                        callee.insert(0, '!');
                    }
                    if matches!(callee.as_str(), "next" | "last" | "redo")
                        && matches!(parent, Parent::Node(n) if field_node(n, "operand").is_some_and(|v| self.is_label(v)))
                    {
                        self.emit(Node::Jump { labeled: true });
                    } else {
                        self.named_call(callee, class(node) != "Call::NameAsMethod");
                    }
                }
                self.visit_fields(node);
            }
            _ => self.visit_fields(node),
        }
    }

    /// A routine declaration: its own unit.
    fn routine(&mut self, node: &RakuAstNode) {
        if let Some(body) = field_node(node, "body") {
            if class(body) == "OnlyStar" {
                return;
            }
            if let [stmt] = statements(body).as_slice()
                && stmt.fields.len() == 1
                && let Some(expr) = field_node(stmt, "expression")
                && matches!(class(expr), "Term::Whatever" | "Stub::Fail" | "Stub::Die")
                && expr.fields.is_empty()
                && (class(expr) != "Term::Whatever" || !returns_whatever(node))
            {
                return;
            }
        }
        let mut name = field_node(node, "name")
            .and_then(name_text)
            .unwrap_or_else(|| "<anon>".into());
        // A private method lives apart from a public one of the same name, so
        // it is named as it is called (`!f`), and `self!f` matches only it.
        if is_private(node) {
            name.insert(0, '!');
        }
        let kind = match class(node) {
            "Method" => "method",
            "Submethod" => "submethod",
            _ => "sub",
        };
        self.unit(name, kind, node);
    }

    fn unit(&mut self, name: String, kind: &'static str, node: &RakuAstNode) {
        let line = if self.line == 0 && kind == "sub" && name == "MAIN" {
            self.unit_line
        } else {
            self.line
        };
        let outer = self.current.replace((name.clone(), kind));
        let body = self.collect(|b| {
            for f in shown_fields(node) {
                if f.name == Some("name") {
                    continue;
                }
                // A routine's own body (a `Blockoid`, or a pointy block's
                // fields) is the unit's body, not a nested closure.
                b.visit_value(&f.value, Parent::Body);
            }
        });
        self.current = outer;
        self.emit(Node::Function {
            name,
            kind: kind.into(),
            line,
            body,
        });
    }

    /// `if`/`unless`/`with`/`without`, chaining `elsif`/`orwith` arms.
    fn branch(&mut self, node: &RakuAstNode) -> Node {
        let test = self.collect_node(field_node(node, "condition"));
        let then = self.collect_body(field_node(node, "then").or_else(|| field_node(node, "body")));
        let arms = field_nodes(node, "elsifs");
        let mut alternate =
            field_node(node, "else").map(|e| Box::new(Node::Group(self.collect_body(Some(e)))));
        for arm in arms.iter().rev() {
            let test = self.collect_node(field_node(arm, "condition"));
            let then = self.collect_body(field_node(arm, "then"));
            alternate = Some(Box::new(Node::Branch {
                test,
                then,
                alternate,
            }));
        }
        Node::Branch {
            test,
            then,
            alternate,
        }
    }

    /// `given`: its `when`/`default` statements are the switch's arms.
    fn given(&mut self, node: &RakuAstNode) {
        let topic = self.collect_node(field_node(node, "source"));
        self.emit(Node::Group(topic));
        let Some(body) = field_node(node, "body") else {
            return;
        };
        self.given_body(body);
    }

    fn given_body(&mut self, body: &RakuAstNode) {
        if let Some(signature) = field_node(body, "signature") {
            self.visit(signature);
        }
        let stmts = statements(body);
        if !stmts.iter().any(|s| is_arm(s)) {
            for stmt in stmts {
                self.visit(stmt);
            }
            return;
        }
        let mut cases = Vec::new();
        for stmt in stmts {
            cases.push(SwitchCase {
                is_default: !is_arm(stmt) || class(stmt) == "Statement::Default",
                body: self.collect(|b| b.visit_arm(stmt)),
            });
        }
        self.emit(Node::Switch { cases });
    }

    /// Direct arms already have a switch or handler decision.
    fn visit_arm(&mut self, stmt: &RakuAstNode) {
        match class(stmt) {
            "Statement::When" | "Statement::Default" => {
                if let Some(cond) = field_node(stmt, "condition") {
                    self.visit(cond);
                }
                if let Some(body) = field_node(stmt, "body") {
                    self.visit_body(body);
                }
            }
            _ if is_arm(stmt) => self.statement(stmt, Parent::None, true),
            _ => self.visit(stmt),
        }
    }

    /// CATCH, CONTROL and QUIT count one handler per arm, else one for all.
    fn catch(&mut self, body: &RakuAstNode) {
        let stmts = statements(body);
        if !stmts.iter().any(|s| is_arm(s)) {
            let body = self.collect_body(Some(body));
            self.emit(Node::Catch { body });
            return;
        }
        for stmt in stmts {
            if is_arm(stmt) {
                let body = self.collect(|b| b.visit_arm(stmt));
                self.emit(Node::Catch { body });
            } else {
                self.visit(stmt);
            }
        }
    }

    /// A statement, with its condition / loop modifiers.
    fn statement(&mut self, node: &RakuAstNode, parent: Parent, arm: bool) {
        let mut modifiers = Vec::new();
        let mut rest = Vec::new();
        for item in shown_fields(node).flat_map(|f| items(&f.value)) {
            match item.node_of() {
                Some(m) if class(m).starts_with("StatementModifier::") => modifiers.push(m),
                _ => rest.push(item),
            }
        }
        let context = if modifiers
            .iter()
            .any(|m| class(m) == "StatementModifier::For")
        {
            Parent::Body
        } else if matches!(parent, Parent::Node(n) if class(n) == "SemiList") {
            Parent::None
        } else {
            Parent::Node(node)
        };
        let given = modifiers
            .iter()
            .any(|m| class(m) == "StatementModifier::Given");
        let expression = self.collect(|b| {
            for item in &rest {
                if given
                    && let Some(block) = item.node_of()
                    && matches!(class(block), "Block" | "PointyBlock")
                {
                    b.given_body(block);
                } else {
                    b.visit_item(item, context);
                }
            }
        });
        // Modifiers apply innermost-first: `EXPR if COND for LIST`.
        let mut lowered = expression;
        for modifier in modifiers {
            let cond = self.collect(|b| b.visit_fields(modifier));
            let kind = class(modifier).trim_start_matches("StatementModifier::");
            lowered = match kind {
                "When" if arm => {
                    lowered.extend(cond);
                    lowered
                }
                "If" | "Unless" | "With" | "Without" | "When" => vec![Node::Branch {
                    test: cond,
                    then: lowered,
                    alternate: None,
                }],
                "For" | "While" | "Until" => {
                    let mut body = cond;
                    body.extend(lowered);
                    vec![Node::Loop { body }]
                }
                _ => {
                    let mut group = cond;
                    group.extend(lowered);
                    group
                }
            };
        }
        for node in lowered {
            self.emit(node);
        }
    }

    fn is_label(&self, node: &RakuAstNode) -> bool {
        class(node) == "Term::Name"
            && positional(node)
                .next()
                .and_then(Item::node_of)
                .and_then(name_text)
                .is_some_and(|name| self.labels.contains(&name))
    }

    fn named_call(&mut self, name: String, method: bool) {
        if matches!(
            (&self.current, method),
            (Some((_, "sub")), false) | (Some((_, "method" | "submethod")), true)
        ) {
            self.emit(Node::Call { callee: Some(name) });
        }
    }

    fn self_call(&mut self, block: bool) {
        if let Some((name, kind)) = &self.current
            && (*kind == "block") == block
        {
            self.emit(Node::Call {
                callee: Some(name.clone()),
            });
        }
    }

    /// Only an invocation of a code variable counts as a call.
    fn code_call(&mut self, operand: Option<&RakuAstNode>) {
        let Some(var) = operand else { return };
        match class(var) {
            "Var::Compiler::Routine" => self.self_call(false),
            "Var::Compiler::Block" => self.self_call(true),
            "Var::Lexical" => {
                if let Some(name) = positional(var)
                    .next()
                    .and_then(Item::as_str)
                    .and_then(|name| name.strip_prefix('&'))
                {
                    self.named_call(name.to_owned(), false);
                }
            }
            "Var::Package" if field_str(var, "sigil") == Some("&") => {
                if let Some(name) = field_node(var, "name").and_then(name_text)
                    && name.starts_with("OUR::")
                {
                    self.sub_call(&name);
                }
            }
            // OUR::f() is a call on a literal lookup in the OUR stash.
            "ApplyPostfix" => {
                if let Some(stash) = field_node(var, "operand")
                    && class(stash) == "Term::Name"
                    && positional(stash)
                        .next()
                        .and_then(Item::node_of)
                        .and_then(name_text)
                        .as_deref()
                        == Some("OUR")
                    && let Some(index) =
                        field_node(var, "postfix").and_then(|p| field_node(p, "index"))
                    && let Some(stmt) = positional(index).next().and_then(Item::node_of)
                    && let Some(name) = field_node(stmt, "expression").and_then(quoted_name)
                {
                    self.named_call(name, false);
                }
            }
            _ => {}
        }
    }

    /// A named call: a jump, `samewith`, or an ordinary call.
    fn call(&mut self, node: &RakuAstNode) {
        let name = field_node(node, "name")
            .and_then(name_text)
            .unwrap_or_default();
        match name.as_str() {
            "next" | "last" | "redo" | "goto" => {
                let labeled = field_node(node, "args")
                    .and_then(|args| positional(args).next())
                    .and_then(Item::node_of)
                    .is_some_and(|v| self.is_label(v));
                if labeled {
                    self.emit(Node::Jump { labeled: true });
                } else if class(node) == "Call::Name" || name == "goto" {
                    self.named_call(name, false);
                }
            }
            "samewith" => self.self_call(false),
            "callsame" | "callwith" | "nextsame" | "nextwith" | "nextcallee" => {}
            "" => {}
            _ => self.sub_call(&name),
        }
        self.visit_fields(node);
    }

    fn sub_call(&mut self, name: &str) {
        let callee = name.strip_prefix("OUR::").unwrap_or(name);
        if !callee.contains("::") {
            self.named_call(callee.to_owned(), false);
        }
    }

    /// Flatten a run of `op` into `runs`, one IR operand per source operand.
    fn fold(&mut self, node: &RakuAstNode, op: LogicalOp, runs: &mut Vec<Node>) {
        for operand in operands(node) {
            match operand.node_of().and_then(unparenthesized) {
                Some(inner) if applied_logical(inner) == Some(op) => self.fold(inner, op, runs),
                _ => {
                    let lowered = self.collect(|b| b.visit_item(operand, Parent::None));
                    runs.push(Node::Group(lowered));
                }
            }
        }
    }
}

/// Whether a block held by `parent` is that statement's body (transparent)
/// rather than a closure value (its own unit).
fn is_body_parent(parent: Parent, block: &str) -> bool {
    let c = match parent {
        Parent::Body => return true,
        Parent::None => return false,
        Parent::Node(node) => class(node),
    };
    if c == "Statement::Whenever" {
        return false;
    }
    if block == "PointyBlock" && matches!(c, "Statement::Expression" | "StatementList") {
        return false;
    }
    c.starts_with("Statement")
        || matches!(
            c,
            "QuotedString"
                | "Heredoc"
                | "Regex::Block"
                | "Regex::Assertion::PredicateBlock"
                | "Regex::Assertion::InterpolatedBlock"
                | "Regex::Quantifier::BlockRange"
                | "Class"
                | "Role"
                | "Grammar"
                | "Module"
                | "Package"
                | "Knowhow"
                | "Native"
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn report(src: &str) -> FileReport {
        analyze_source(Path::new("t.raku"), src)
    }

    fn find<'a>(
        fns: &'a [cccc_core::report::FunctionReport],
        name: &str,
    ) -> Option<&'a cccc_core::report::FunctionReport> {
        fns.iter().find_map(|f| {
            if f.name == name {
                Some(f)
            } else {
                find(&f.children, name)
            }
        })
    }

    fn scores(src: &str, name: &str) -> (u32, u32) {
        let r = report(src);
        assert!(
            r.parse_errors.is_empty(),
            "parse errors: {:?}",
            r.parse_errors
        );
        let f = find(&r.functions, name).unwrap_or_else(|| panic!("no function {name}"));
        (f.cognitive, f.cyclomatic)
    }

    #[test]
    fn regex_assertion_and_range_run_in_place() {
        let src = "sub pattern($x) { $x ~~ / <{ $x ?? 'a' !! 'b' }> / }
                   sub repeat-count($x) { $x ~~ / a ** { $x ?? 1 !! 2 } / }";
        for name in ["pattern", "repeat-count"] {
            assert_eq!(scores(src, name), (1, 2));
        }
        assert!(report(src).functions.iter().all(|f| f.children.is_empty()));
    }

    #[test]
    fn given_modifier_is_a_switch() {
        let src = "sub g($x) { { when 1 { .say }; when 2 { .note } } given $x }
                   sub h($x) { { .say when 1; .note when 2 } given $x }";
        for name in ["g", "h"] {
            assert_eq!(scores(src, name), (1, 3));
        }
    }

    #[test]
    fn unit_main_skips_pod_and_accepts_split_declarations() {
        for (src, line) in [
            (
                "use v6.d;\n=begin pod\nunit sub MAIN();\n=end pod\n\nunit sub MAIN($x);\nsay $x if $x;",
                6,
            ),
            ("use v6.d;\n\nunit sub\n MAIN($x);\nsay $x if $x;", 3),
        ] {
            assert_eq!(scores(src, "MAIN"), (1, 2));
            assert_eq!(report(src).functions[0].line, line);
        }
    }

    #[test]
    fn parenthesized_loop_control_calls_can_recurse() {
        for name in ["next", "last", "redo"] {
            let src = format!("sub {name}($n) {{ {name}($n - 1) if $n }}");
            assert_eq!(scores(&src, name), (2, 2));
        }
        assert_eq!(
            scores("sub f(@a) { L: for @a { next L; next(L); L.next } }", "f"),
            (4, 2)
        );
    }

    #[test]
    fn goto_scores_arguments_and_only_jumps_to_labels() {
        let src = "sub goto($x) { $x }
                   sub run($x) { goto($x && $x ?? 1 !! 2) }
                   sub jump(@a) { L: for @a { goto(L) } }";
        assert_eq!(scores(src, "run"), (2, 3));
        assert_eq!(scores(src, "jump"), (2, 2));
    }

    #[test]
    fn our_code_variable_recursion() {
        assert_eq!(scores("our sub beta { &OUR::beta() }", "beta"), (1, 1));
        assert_eq!(scores("sub beta { &Other::beta() }", "beta"), (0, 1));
    }

    #[test]
    fn whatever_return_is_not_a_stub() {
        let src = "sub range-end(--> Whatever) { * }
                   sub end-val() returns Whatever { * }
                   sub stub { * }";
        assert_eq!(scores(src, "range-end"), (0, 1));
        assert_eq!(scores(src, "end-val"), (0, 1));
        assert_eq!(report(src).functions.len(), 2);
    }

    #[test]
    fn interpolation_runs_in_place() {
        let src = r#"sub render($n) { $n ?? "{ render($n) }" !! "" }"#;
        assert_eq!(scores(src, "render"), (2, 2));
        assert!(report(src).functions[0].children.is_empty());
        let src = r#"sub words($n) {
    say qq[{ $n ?? 1 !! 0 }];
    say Q:c[{ $n ?? 1 !! 0 }];
    say qq:to/END/;
    { $n ?? 1 !! 0 }
    END
}"#;
        assert_eq!(scores(src, "words"), (3, 4));
    }

    #[test]
    fn given_without_arms_is_transparent() {
        assert_eq!(
            scores("sub show($x) { given $x { .say if .defined } }", "show"),
            (1, 2)
        );
    }

    #[test]
    fn given_modifier_when_is_an_arm() {
        assert_eq!(
            scores("sub topic($x) { given $x { .say when 1 } }", "topic"),
            (1, 2)
        );
    }

    #[test]
    fn recursion_respects_call_kind() {
        let src = "sub parse($x) { $x.parse }; class A { method say { say 1 }; method wc { (1,2).map(*.wc) }; method elems { (1,2).elems } }";
        for name in ["parse", "say", "wc"] {
            assert_eq!(scores(src, name), (0, 1));
        }
        assert_eq!(scores(src, "elems"), (1, 1));
    }

    #[test]
    fn unit_main_has_declaration_line() {
        let src = "use v6.d;\n\n#| Entry point\nunit sub MAIN(\n Str $file\n);\nsay $file;";
        assert_eq!(report(src).functions[0].line, 4);
    }

    #[test]
    fn grouped_blocks_are_values() {
        let src =
            "sub f(@a) { my &f = ({ 1 }); my @h = [ { 2 } ]; @a.sort(:by({ $_ ?? 1 !! 0 })) }";
        assert_eq!(scores(src, "f"), (0, 1));
        assert_eq!(report(src).functions[0].children.len(), 3);
    }

    #[test]
    fn comment_and_pod_tables_preserve_routines() {
        for table in [
            "# +------+------+------+------+------+\n".repeat(250),
            format!(
                "=begin pod\n{}=end pod\n",
                "+-----+-----+-----+-----+\n".repeat(300)
            ),
        ] {
            let src = format!("sub f($x) {{ $x ?? 1 !! 0 }}\n{table}sub g {{ 1 }}\n");
            assert_eq!(scores(&src, "f"), (1, 2));
            assert_eq!(scores(&src, "g"), (0, 1));
        }
    }

    #[test]
    fn chain_scan_skips_non_code() {
        // Use a small limit so each example exercises the scanner.
        for text in [
            "# 1 + 2 + 3\n",
            "#`{ outer { 1 + 2 + 3 } }",
            "=begin pod\n1 + 2 + 3\n=end pod\n",
            "=for para\n1 + 2 + 3\n\n",
            "=head1 1 + 2 + 3\n\n",
            "=item 1 + 2 + 3\n\n",
            "=finish\n1 + 2 + 3\n",
            "'1 + 2 + 3'",
            r#""1 + 2 + 3""#,
            "qq[1 + 2 + 3]",
            "qq:to/END/;\n1 + 2 + 3\nEND\n",
        ] {
            assert!(!excessive_chain(text, 2), "{text}");
        }
        assert!(excessive_chain("1 + #`{ + } 2 # +\n + 3", 2));
        assert!(excessive_chain("=begin pod\ntext\n=end pod\n1+2+3", 2));
    }

    #[test]
    fn chain_scan_skips_quotes_and_resumes_after_them() {
        for text in [
            "Q｢1+2+3｣",
            "q⟦1+2+3⟧",
            "qq{1+2+3}",
            "qw<1+2+3>",
            "qx/1+2+3/",
            "｢1+2+3｣",
            "«1+2+3»",
            "<<1+2+3>>",
            "rx/ a+a+a /",
            "m:i[ a+a+a ]",
            "s/a+a+a/1+2+3/",
            "tr[a+a+a][1+2+3]",
            "/ a+a+a /",
            "q:to/A/; q:to/B/;\nfoo\nA\n1+2+3\nB\n",
        ] {
            assert!(!excessive_chain(text, 2), "{text}");
            assert!(excessive_chain(&format!("{text}; 1+2+3"), 2), "{text}");
        }
    }

    #[test]
    fn chain_scan_counts_symbolic_and_word_infixes() {
        for op in [
            "-", "*", "+", "~", "/", "%", "==", "<", "eq", "div", "x", "and", "&&", "+^", "~^",
            "~~", "×", "(elem)",
        ] {
            assert!(excessive_chain(&format!("$x {op} $y {op} $z"), 2), "{op}");
        }
        assert!(excessive_chain("1-2-3", 2));
        assert!(excessive_chain("sub s($q) { $q / $q / $q }", 2));
    }

    #[test]
    fn apostrophe_identifier_does_not_hide_a_chain() {
        let src = format!(
            "sub don't-stop($a) {{ {} }}",
            vec!["$a"; 12_500].join(" + ")
        );
        assert!(report(&src).parse_errors[0].contains("file skipped"));
    }

    #[test]
    fn chain_scan_counts_only_infix_operators() {
        for text in [
            "$a++", "++$a", "$a--", "--$a", "$a += 1", "$a ~= 1", "+$a", "~$a", "+-----+",
        ] {
            assert!(!excessive_chain(text, 1), "{text}");
        }
        assert!(!excessive_chain("1+2, 3+4; 5+6, 7+8", 2));
        assert!(excessive_chain("5+6 && 7+8", 3));
        assert!(excessive_chain("$a+($b+$c)+$d", 2));
        assert!(excessive_chain("'a' ~ 'b' ~ 'c'", 2));
    }

    #[test]
    fn excessive_infix_chains_are_refused() {
        for op in [" + ", " ~ ", " - "] {
            let src = format!("sub f($a) {{ {} }}", vec!["$a"; 12_500].join(op));
            let r = report(&src);
            assert!(r.functions.is_empty());
            assert!(r.parse_errors[0].contains("file skipped"));
        }
        assert_eq!(scores("sub ok { 1 }", "ok"), (0, 1));
    }

    #[test]
    fn block_recursion_uses_block_identity() {
        for (call, expected) in [
            ("samewith($_)", 0),
            ("&?ROUTINE($_)", 0),
            ("&?BLOCK($_)", 1),
        ] {
            let src = format!("multi sub walk(@a) {{ @a.map({{ {call} }}) }}");
            assert_eq!(scores(&src, "<block>"), (expected, 1));
        }
    }

    #[test]
    fn modifier_when_is_a_handler() {
        assert_eq!(
            scores("sub b { CATCH { .note when X::AdHoc } }", "b"),
            (1, 2)
        );
        assert_eq!(
            scores("sub ctl { CONTROL { .note when CX::Warn } }", "ctl"),
            (1, 2)
        );
        let src = "sub handler($s) { react { whenever $s { QUIT { .note when X::AdHoc } } } }";
        assert_eq!(scores(src, "<block>"), (1, 2));
    }

    #[test]
    fn quit_counts_default_as_a_handler() {
        let src = "sub quit-test($s) { supply { whenever $s { QUIT { when X::AdHoc { .note if .message }; default { .rethrow } } } } }";
        assert_eq!(scores(src, "<block>"), (4, 4));
    }

    #[test]
    fn operator_recursion_uses_full_name() {
        let src = "sub infix:<⊕>($a,$b) { infix:<+>($a,$b) }; sub infix:<⊗>($a,$b) { $a ⊗ $b }; sub postfix:<‼>($n) { $n‼ }";
        assert_eq!(scores(src, "infix:<⊕>"), (0, 1));
        assert_eq!(scores(src, "infix:<⊗>"), (1, 1));
        assert_eq!(scores(src, "postfix:<‼>"), (1, 1));
    }

    #[test]
    fn jumps_require_labels() {
        let src = "use v6.e.PREVIEW; sub a(@a) { for @a -> $x { next $x * 2 if $x } }; sub b(@a) { OUTER: for @a { OUTER.next; OUTER.last } }";
        assert_eq!(scores(src, "a"), (3, 3));
        assert_eq!(scores(src, "b"), (3, 2));
    }

    #[test]
    fn regex_literal_code_runs_in_place() {
        let src = r#"my regex r { \d+ { say $/ ?? 1 !! 0 } }; sub f($s) { $s ~~ / (\d+) { say $0 ?? 1 !! 0 } <?{ $0 > 1 && $0 < 9 }> / }"#;
        assert_eq!(scores(src, "f"), (2, 3));
        let r = report(src);
        assert_eq!(r.functions.len(), 1);
        assert!(r.functions[0].children.is_empty());
    }

    #[test]
    fn stubs_are_not_units() {
        let src = "use NativeCall; sub c_abs(int32 --> int32) is native is symbol('abs') { * }; proto sub area(|) {*}; role Shape { method area { ... } }; sub stub { !!! }; sub real { }";
        let r = report(src);
        assert!(r.parse_errors.is_empty());
        assert_eq!(r.functions.len(), 1);
        assert_eq!(r.functions[0].name, "real");
    }

    #[test]
    fn pointy_for_body_is_transparent() {
        let src = "sub pf(@a) { -> $x { say $x if $x } for @a }";
        assert_eq!(scores(src, "pf"), (3, 3));
        assert!(report(src).functions[0].children.is_empty());
    }

    #[test]
    fn qualified_calls_and_accessors() {
        let src = "our sub i($n) { OUR::i($n) }; sub load($f) { YAML::load($f) }; class K { method v2 { $.v2 } }";
        assert_eq!(scores(src, "i"), (1, 1));
        assert_eq!(scores(src, "load"), (0, 1));
        assert_eq!(scores(src, "v2"), (1, 1));
    }

    #[test]
    fn whenever_is_a_callback() {
        let src = "sub k($s) { react { whenever $s -> $v { say $v if $v } } }";
        assert_eq!(scores(src, "k"), (0, 1));
        assert_eq!(scores(src, "<block>"), (1, 2));
    }

    #[test]
    fn multi_recursion_is_by_name() {
        let src = "class Point { multi method new($x,$y) { self.new(:$x, :$y) } }";
        assert_eq!(scores(src, "new"), (1, 1));
    }

    #[test]
    fn sonar_sum_of_primes_is_7() {
        let src = r#"
sub sum-of-primes($max) {
    my $total = 0;
    OUTER: for 2..$max -> $i {
        for 2..^$i -> $j {
            next OUTER if $i %% $j;
        }
        $total += $i;
    }
    return $total;
}
"#;
        assert_eq!(scores(src, "sum-of-primes"), (7, 4));
    }

    #[test]
    fn sonar_get_words_is_1() {
        let src = r#"
sub get-words($number) {
    given $number {
        when 1 { "one" }
        when 2 { "a couple" }
        default { "lots" }
    }
}
"#;
        assert_eq!(scores(src, "get-words"), (1, 3));
    }

    #[test]
    fn if_elsif_else_scores_flat() {
        let src = "sub f($x, $y) { if $x { 1 } elsif $y { 2 } else { 3 } }";
        assert_eq!(scores(src, "f"), (3, 3));
    }

    #[test]
    fn with_orwith_without_are_branches() {
        let src = "sub f($x, $y) { with $y { .say } orwith $x { 1 } else { 2 }; say 1 without $y }";
        assert_eq!(scores(src, "f"), (4, 4));
    }

    #[test]
    fn logical_runs_fold() {
        // `&&` run + `||` = 2; `//` = 1; `andthen` + `orelse` = 2.
        let src = "sub f($x, $y) { my $z = $x && $y && $x || $y; my $d = $x // 0; my $a = $x andthen $y orelse 5 }";
        assert_eq!(scores(src, "f").0, 5);
    }

    #[test]
    fn assignment_forms_are_transparent() {
        let src = "sub f($x) { my $d = $x; $d //= 3; $d ||= 4 }";
        assert_eq!(scores(src, "f"), (0, 1));
    }

    #[test]
    fn ternary_and_null_guard() {
        // `.?` adds a path (cyclomatic) but no cognitive point.
        let src = "sub f($x) { my $t = $x ?? 1 !! 2; $x.?foo }";
        assert_eq!(scores(src, "f"), (1, 3));
    }

    #[test]
    fn loops() {
        let src = "sub f($x, $y) { while $x { last }; until $y { last }; loop (my $i = 0; $i < 3; $i++) { }; repeat { } while $x; .say for 1..3 }";
        assert_eq!(scores(src, "f"), (5, 6));
    }

    #[test]
    fn closures_are_units() {
        let src = "sub f(@a) { @a.map: -> $v { $v > 1 ?? $v !! 0 } }";
        let r = report(src);
        let f = find(&r.functions, "f").unwrap();
        assert_eq!(f.cognitive, 0);
        assert_eq!(find(&r.functions, "<block>").unwrap().cognitive, 1);
    }

    #[test]
    fn catch_clauses() {
        let src = "sub f {\n  try {\n    die 'x';\n    CATCH {\n      when X::AdHoc { 1 }\n      default { 2 }\n    }\n  }\n}";
        assert_eq!(scores(src, "f").0, 2);
    }

    #[test]
    fn recursion_via_method_and_samewith() {
        let src = "class Foo {\n  method bar($k) { $k > 1 ?? self.bar($k - 1) !! 0 }\n  multi method baz(Int $i) { samewith($i.Str) }\n}";
        let r = report(src);
        assert_eq!(find(&r.functions, "bar").unwrap().cognitive, 2);
        assert_eq!(find(&r.functions, "baz").unwrap().cognitive, 1);
    }

    #[test]
    fn parentheses_preserve_logical_runs() {
        assert_eq!(scores("sub f($a,$b,$c) { $a && ($b && $c) }", "f"), (1, 3));
        assert_eq!(
            scores("sub f($a,$b,$c) { (($a && $b)) && $c }", "f"),
            (1, 3)
        );
        assert_eq!(scores("sub f($a,$b,$c) { $a && ($b || $c) }", "f"), (2, 3));
    }

    #[test]
    fn topic_null_guard() {
        assert_eq!(scores("sub f { .?foo }", "f"), (0, 2));
        assert_eq!(scores("sub f { .foo }", "f"), (0, 1));
    }

    #[test]
    fn hyper_null_guard() {
        assert_eq!(
            scores("my @o; my &b = { @o>>.?not_here }; b();", "<block>"),
            (0, 2)
        );
    }

    #[test]
    fn qualified_method_is_not_recursion() {
        let src = "class NewFromMu { has $.x; method new($a) { self.Mu::new(:x($a)) } }";
        assert_eq!(scores(src, "new"), (0, 1));
    }

    #[test]
    fn routine_variable_recursion() {
        let src = "sub fibonacci($n) { $n < 2 ?? 1 !! &?ROUTINE($n - 2) + &?ROUTINE($n - 1) }";
        assert_eq!(scores(src, "fibonacci"), (3, 2));
        assert_eq!(scores("sub f { &?ROUTINE }", "f"), (0, 1));
    }

    #[test]
    fn lexical_code_recursion() {
        assert_eq!(scores("sub f($n) { $n ?? &f($n - 1) !! 0 }", "f"), (2, 2));
        assert_eq!(scores("sub f($f) { &f; $f() }", "f"), (0, 1));
    }

    #[test]
    fn code_as_method_recursion() {
        assert_eq!(
            scores("sub f($n) { $n ?? ($n - 1).&f() !! 0 }", "f"),
            (2, 2)
        );
        assert_eq!(scores("sub f($n) { $n.&?ROUTINE() }", "f"), (1, 1));
    }

    #[test]
    fn returned_pointy_block_is_a_unit() {
        let src = "sub make-checker { -> $x { $x ?? 1 !! 0 } }";
        assert_eq!(scores(src, "make-checker"), (0, 1));
        assert_eq!(scores(src, "<block>"), (1, 2));
        assert_eq!(scores("my $s = sub { -> { 3 } };", "<block>"), (0, 1));
        assert_eq!(scores("sub f { { 1 ?? 2 !! 3 } }", "f"), (1, 2));
        assert_eq!(
            scores("sub f(@a) { for @a -> $x { $x ?? 1 !! 0 } }", "f"),
            (3, 3)
        );
    }

    #[test]
    fn given_visits_signature() {
        let src = "sub f($x) { given $x -> $v where { $_ > 0 && $_ < 10 } { default { 1 } } }";
        assert_eq!(scores(src, "<block>"), (1, 2));
    }

    #[test]
    fn given_nests_direct_statements() {
        let src = r#"sub f($x) { given $x { if $_ < 0 { say "n" }; when 1 { say "one" }; default { say "o" } } }"#;
        assert_eq!(scores(src, "f"), (3, 3));
    }

    #[test]
    fn quoted_method_recursion() {
        let src = r#"class Foo { method f($n) { $n ?? self."f"($n - 1) !! 0 } }"#;
        assert_eq!(scores(src, "f"), (2, 2));
        let src = r#"class Foo { method f($name) { self."$name"(); self."f$name"() } }"#;
        assert_eq!(scores(src, "f"), (0, 1));
    }

    #[test]
    fn private_method_recursion() {
        let src = "class A { method !f($n) { self!f($n - 1) if $n } }";
        assert_eq!(scores(src, "!f"), (2, 2));
        // A public method calling the private one of the same name, and back,
        // is not recursion.
        let src = "class A { method !f { 1 }; method f { self!f }; method !g { self.g }; method g { 1 } }";
        assert_eq!(scores(src, "f"), (0, 1));
        assert_eq!(scores(src, "!g"), (0, 1));
    }

    #[test]
    fn direct_to_ir_leaves_the_stack_guard_unarmed() {
        std::thread::spawn(|| {
            let (_, errors) = to_ir(Path::new("t.raku"), "sub f { 1 }");
            assert!(errors.is_empty(), "{errors:?}");
            assert!(!mutsu_syntax::native_stack::stack_floor_armed());
        })
        .join()
        .unwrap();
    }

    #[test]
    fn long_elsif_chain_scores_flat() {
        let src = format!(
            "sub f($x) {{ if $x {{ }} {} }}",
            "elsif $x { } ".repeat(2000)
        );
        assert_eq!(scores(&src, "f"), (2001, 2002));
    }

    #[test]
    fn deep_nesting_is_analyzed() {
        let n = 200;
        let src = format!("sub f($x) {{{}1{}}}", "if $x {".repeat(n), "}".repeat(n));
        let expected = (n * (n + 1) / 2) as u32;
        assert_eq!(scores(&src, "f").0, expected);
    }

    #[test]
    fn attribute_default_scores_once() {
        // mutsu also keeps the default in an implicit `will build` trait.
        let attr = report("class A { has $.x = $*FOO // 42; }");
        let var = report("my $x = $*FOO // 42;");
        assert!(attr.parse_errors.is_empty(), "{:?}", attr.parse_errors);
        assert_eq!(
            (attr.cognitive, attr.cyclomatic),
            (var.cognitive, var.cyclomatic)
        );
    }

    #[test]
    fn pod_config_is_not_code() {
        let r = report("=begin table :k1{2, 4}\nfoo\n=end table\n");
        assert!(r.parse_errors.is_empty(), "{:?}", r.parse_errors);
        assert!(r.functions.is_empty(), "{:?}", r.functions);
    }

    #[test]
    fn regex_alternation_is_transparent() {
        let src = "sub f($s) { $s ~~ / \\d+ || <alpha> / }";
        assert_eq!(scores(src, "f"), (0, 1));
    }
}
