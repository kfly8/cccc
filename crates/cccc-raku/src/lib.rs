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
//!   non-decision arm). A `when` outside a `given` (topicalized by `for`, say)
//!   is a `Branch`.
//! - `CATCH` / `CONTROL` → one [`Node::Catch`] per `when` / `default` clause
//!   in it (each is a handler, like a `catch` clause), or one for the whole
//!   phaser when it has none. `try` scores at the surrounding level.
//! - `&&` / `and`, `||` / `or` → folded [`Node::Logical`]; `//` and `orelse`
//!   (and `notandthen`) → `Coalesce`; `andthen` → `And`. `^^` / `xor` and the
//!   assignment forms (`||=`, `//=`) add nothing.
//! - `.?method` → [`Node::NullGuard`].
//! - labelled `next` / `last` / `redo` → [`Node::Jump`] `{ labeled: true }`.
//! - calls → [`Node::Call`] for recursion detection: `f()`, `f arg`,
//!   `Pkg::f()` and `$obj.f` yield `Some("f")`; `samewith` calls the enclosing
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
use mutsu_syntax::rakuast::{origin::origin_of, unit_source::LINE_ATTR};
use mutsu_syntax::{
    Diagnostic, Item, ItemView, RakuAstField, RakuAstFieldValue as Value, RakuAstNode,
};

/// File extensions analyzed by default (when `--ext` is not given). `.t` is
/// left to Perl; pass `--ext` to route Raku test files here.
pub const DEFAULT_EXTS: &[&str] = &["raku", "rakumod", "rakutest", "p6", "pm6", "pl6", "t6"];

/// Parse `source` and produce its [`FileReport`], scoring via the core engine.
pub fn analyze_source(path: &Path, source: &str) -> FileReport {
    guard::analyze(path, source, to_ir)
}

/// Parse `source` and lower it to the complexity IR, returning the unit-level
/// nodes plus any parse-error messages. When mutsu cannot parse a statement it
/// skips it and the rest is still lowered.
pub fn to_ir(_path: &Path, source: &str) -> (Vec<Node>, Vec<String>) {
    // mutsu-syntax bounds parser recursion at a small fixed depth on a thread
    // whose native stack floor is not armed. `guard::analyze` runs this near
    // the top of a stack of at least `STACK_SIZE`, so arm the floor for it
    // (less a margin for the frames already on it) and let the parser use the
    // real headroom.
    mutsu_syntax::arm_stack_guard(guard::STACK_SIZE - (8 << 20));
    let parsed = mutsu_syntax::parse(source, &mutsu_syntax::ParseOptions::default());
    let errors = parsed.diagnostics.iter().map(error_message).collect();
    let mut builder = Builder::default();
    builder.stack.push(Vec::new());
    if let Some(tree) = parsed.tree() {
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

/// Fields mutsu keeps for its own use and leaves out of the RakuAST it prints
/// (`.AST.raku`): copies of source text or of nodes shown elsewhere, and
/// implicit parts. Walking them would count the same code twice.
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
/// trait mutsu adds to an attribute with a default: it carries a copy of the
/// `initializer`, which is walked already.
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

/// The items of the positional (unnamed) fields.
fn positional(node: &RakuAstNode) -> impl Iterator<Item = &Item> {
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
    (!parts.is_empty()).then(|| parts.join("::"))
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

/// What holds a node being visited: it decides whether a block there is a
/// statement's body (transparent) or a closure value (its own unit).
#[derive(Clone, Copy)]
enum Parent<'a> {
    None,
    /// A routine's or a pointy block's own body.
    Body,
    Node(&'a RakuAstNode),
}

#[derive(Default)]
struct Builder {
    /// Collector stack; `stack.last_mut()` receives emitted nodes.
    stack: Vec<Vec<Node>>,
    /// Names of the enclosing routines (for `samewith`).
    routines: Vec<String>,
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
        self.lower(node, parent);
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
                if is_body_parent(parent) {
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
            "Statement::Catch" | "Statement::Control" => self.catch(node),
            "Statement::Expression" => self.statement(node),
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
            "ApplyPostfix" => {
                let guarded = field_node(node, "postfix")
                    .is_some_and(|p| field_str(p, "dispatch") == Some(".?"));
                if guarded {
                    let body = self.collect(|b| b.visit_fields(node));
                    self.emit(Node::NullGuard { body });
                } else {
                    self.visit_fields(node);
                }
            }
            "Call::Name" | "Call::Name::WithoutParentheses" => self.call(node),
            "Call::Method" => {
                if let Some(name) = field_node(node, "name").and_then(name_text) {
                    let callee = name.rsplit("::").next().unwrap_or(&name).to_string();
                    self.emit(Node::Call {
                        callee: Some(callee),
                    });
                }
                self.visit_fields(node);
            }
            _ => self.visit_fields(node),
        }
    }

    /// A routine declaration: its own unit.
    fn routine(&mut self, node: &RakuAstNode) {
        let name = field_node(node, "name")
            .and_then(name_text)
            .unwrap_or_else(|| "<anon>".into());
        let kind = match class(node) {
            "Method" => "method",
            "Submethod" => "submethod",
            _ => "sub",
        };
        self.unit(name, kind, node);
    }

    fn unit(&mut self, name: String, kind: &str, node: &RakuAstNode) {
        let line = self.line;
        self.routines.push(name.clone());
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
        self.routines.pop();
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
        let mut cases = Vec::new();
        for stmt in statements(body) {
            match class(stmt) {
                "Statement::When" => {
                    let body = self.collect(|b| b.visit_when(stmt));
                    cases.push(SwitchCase {
                        is_default: false,
                        body,
                    });
                }
                "Statement::Default" => {
                    let body = self.collect_body(field_node(stmt, "body"));
                    cases.push(SwitchCase {
                        is_default: true,
                        body,
                    });
                }
                _ => self.visit(stmt),
            }
        }
        self.emit(Node::Switch { cases });
    }

    fn visit_when(&mut self, when: &RakuAstNode) {
        if let Some(cond) = field_node(when, "condition") {
            self.visit(cond);
        }
        if let Some(body) = field_node(when, "body") {
            self.visit_body(body);
        }
    }

    /// `CATCH`/`CONTROL`: one handler per `when`/`default`, else one for all.
    fn catch(&mut self, node: &RakuAstNode) {
        let Some(body) = field_node(node, "body") else {
            return;
        };
        let stmts = statements(body);
        let has_arms = stmts
            .iter()
            .any(|s| matches!(class(s), "Statement::When" | "Statement::Default"));
        if !has_arms {
            let body = self.collect_body(Some(body));
            self.emit(Node::Catch { body });
            return;
        }
        for stmt in stmts {
            match class(stmt) {
                "Statement::When" => {
                    let body = self.collect(|b| b.visit_when(stmt));
                    self.emit(Node::Catch { body });
                }
                "Statement::Default" => {
                    let body = self.collect_body(field_node(stmt, "body"));
                    self.emit(Node::Catch { body });
                }
                _ => self.visit(stmt),
            }
        }
    }

    /// A statement, with its condition / loop modifiers.
    fn statement(&mut self, node: &RakuAstNode) {
        let mut modifiers = Vec::new();
        let mut rest = Vec::new();
        for item in shown_fields(node).flat_map(|f| items(&f.value)) {
            match item.node_of() {
                Some(m) if class(m).starts_with("StatementModifier::") => modifiers.push(m),
                _ => rest.push(item),
            }
        }
        let expression = self.collect(|b| {
            for item in &rest {
                b.visit_item(item, Parent::Node(node));
            }
        });
        // Modifiers apply innermost-first: `EXPR if COND for LIST`.
        let mut lowered = expression;
        for modifier in modifiers {
            let cond = self.collect(|b| b.visit_fields(modifier));
            let kind = class(modifier).trim_start_matches("StatementModifier::");
            lowered = match kind {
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

    /// A named call: a jump, `samewith`, or an ordinary call.
    fn call(&mut self, node: &RakuAstNode) {
        let name = field_node(node, "name")
            .and_then(name_text)
            .unwrap_or_default();
        match name.as_str() {
            "next" | "last" | "redo" => {
                let labeled = field_node(node, "args").is_some_and(|args| !args.fields.is_empty());
                if labeled {
                    self.emit(Node::Jump { labeled: true });
                }
                return;
            }
            "goto" => {
                self.emit(Node::Jump { labeled: true });
                return;
            }
            "samewith" => {
                let callee = self.routines.last().cloned();
                self.emit(Node::Call { callee });
            }
            "callsame" | "callwith" | "nextsame" | "nextwith" | "nextcallee" => {}
            "" => {}
            _ => {
                let callee = name.rsplit("::").next().unwrap_or(&name).to_string();
                self.emit(Node::Call {
                    callee: Some(callee),
                });
            }
        }
        self.visit_fields(node);
    }

    /// Flatten a run of `op` into `runs`, one IR operand per source operand.
    fn fold(&mut self, node: &RakuAstNode, op: LogicalOp, runs: &mut Vec<Node>) {
        for operand in operands(node) {
            match operand.node_of() {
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
fn is_body_parent(parent: Parent) -> bool {
    let c = match parent {
        Parent::Body => return true,
        Parent::None => return false,
        Parent::Node(node) => class(node),
    };
    c.starts_with("Statement")
        || matches!(
            c,
            "Class" | "Role" | "Grammar" | "Module" | "Package" | "Knowhow" | "Native"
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
    fn deep_nesting_is_analyzed() {
        let n = 200;
        let src = format!("sub f($x) {{{}1{}}}", "if $x {".repeat(n), "}".repeat(n));
        let expected = (n * (n + 1) / 2) as u32;
        assert_eq!(scores(&src, "f").0, expected);
    }

    #[test]
    fn regex_alternation_is_transparent() {
        let src = "sub f($s) { $s ~~ / \\d+ || <alpha> / }";
        assert_eq!(scores(src, "f"), (0, 1));
    }
}
