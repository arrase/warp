//! Qwen4 `llguidance` grammar compiler (JSON Schema response formats + XML tool-call Lark).

use std::collections::HashSet;
use std::sync::{Arc, Mutex};

use warp_ffi::LlgTokenizerHandle;

use crate::chat::ToolDefinition;
use crate::error::TokenizerError;
use crate::grammar_common::{
    CACHE_TAG_LARK, CompiledGrammar, DEFAULT_MATCHER_CACHE_CAPACITY, LarkGrammarWriter,
    LruMatcherCache, ResponseFormat, StringLarkConstraint, TOOL_CHOICE_NONE_BIAS, ToolChoice,
    canonical_json_string, collect_object_keys_in_order, compile_or_clone_cached,
    compile_response_format_shared, lark_string_literal, parse_object_properties,
    parse_required_keys, parse_string_lark_constraint, select_and_validate_tools,
    validate_tool_parameters_object,
};
use crate::qwen4::tokenizer::{Qwen4Tokenizer, TOKEN_TOOL_CALL_CLOSE, TOKEN_TOOL_CALL_OPEN};

pub struct Qwen4GrammarCompiler {
    llg_tokenizer: Arc<LlgTokenizerHandle>,
    cache: Mutex<LruMatcherCache>,
    tool_call_open_id: i32,
    tool_call_close_id: i32,
}

impl Qwen4GrammarCompiler {
    pub fn from_tokenizer(tokenizer: &Qwen4Tokenizer) -> Result<Self, TokenizerError> {
        Self::from_tokenizer_with_capacity(tokenizer, DEFAULT_MATCHER_CACHE_CAPACITY)
    }

    pub fn from_tokenizer_with_capacity(
        tokenizer: &Qwen4Tokenizer,
        capacity: usize,
    ) -> Result<Self, TokenizerError> {
        let tool_call_open_id = tokenizer.token_to_id("<tool_call>").ok_or_else(|| {
            TokenizerError::GrammarCompile("tokenizer missing '<tool_call>' special token".into())
        })?;
        let tool_call_close_id = tokenizer.token_to_id("</tool_call>").ok_or_else(|| {
            TokenizerError::GrammarCompile("tokenizer missing '</tool_call>' special token".into())
        })?;
        let llg_tok = tokenizer.build_llg_tokenizer()?;
        Ok(Self::from_llg_tokenizer_with_tool_tokens(
            Arc::new(llg_tok),
            tool_call_open_id,
            tool_call_close_id,
            capacity,
        ))
    }

    pub fn from_llg_tokenizer(llg_tokenizer: Arc<LlgTokenizerHandle>, capacity: usize) -> Self {
        Self::from_llg_tokenizer_with_tool_tokens(
            llg_tokenizer,
            TOKEN_TOOL_CALL_OPEN,
            TOKEN_TOOL_CALL_CLOSE,
            capacity,
        )
    }

    pub fn from_llg_tokenizer_with_tool_tokens(
        llg_tokenizer: Arc<LlgTokenizerHandle>,
        tool_call_open_id: i32,
        tool_call_close_id: i32,
        capacity: usize,
    ) -> Self {
        Self {
            llg_tokenizer,
            cache: Mutex::new(LruMatcherCache::new(capacity)),
            tool_call_open_id,
            tool_call_close_id,
        }
    }

    pub fn cache_len(&self) -> usize {
        self.cache
            .lock()
            .expect("grammar cache mutex poisoned")
            .len()
    }

    pub fn llg_tokenizer(&self) -> &Arc<LlgTokenizerHandle> {
        &self.llg_tokenizer
    }

    pub fn compile_response_format(
        &self,
        format: &ResponseFormat,
        prompt_opens_thought: bool,
    ) -> Result<CompiledGrammar, TokenizerError> {
        compile_response_format_shared(
            &self.llg_tokenizer,
            &self.cache,
            format,
            prompt_opens_thought,
        )
    }

    pub fn compile_tools(
        &self,
        tools: &[ToolDefinition],
        tool_choice: &ToolChoice,
        parallel_tool_calls: bool,
        prompt_opens_thought: bool,
    ) -> Result<CompiledGrammar, TokenizerError> {
        match tool_choice {
            ToolChoice::None => {
                return Ok(CompiledGrammar {
                    matcher: None,
                    lazy_tool_trigger: false,
                    grammar_after_thought: prompt_opens_thought,
                    extra_logit_biases: vec![(self.tool_call_open_id, TOOL_CHOICE_NONE_BIAS)],
                });
            }
            ToolChoice::Auto if tools.is_empty() => {
                return Ok(CompiledGrammar {
                    matcher: None,
                    lazy_tool_trigger: false,
                    grammar_after_thought: prompt_opens_thought,
                    extra_logit_biases: Vec::new(),
                });
            }
            _ => {}
        }

        let lark = translate_tools_to_lark_with_ids(
            tools,
            tool_choice,
            parallel_tool_calls,
            self.tool_call_open_id,
            self.tool_call_close_id,
        )?;
        let matcher = compile_or_clone_cached(&self.cache, CACHE_TAG_LARK, &lark, |spec| {
            self.llg_tokenizer
                .new_lark_matcher(spec)
                .map_err(TokenizerError::BadRequest)
        })?;

        Ok(CompiledGrammar {
            matcher: Some(matcher),
            lazy_tool_trigger: matches!(tool_choice, ToolChoice::Auto),
            grammar_after_thought: prompt_opens_thought,
            extra_logit_biases: Vec::new(),
        })
    }
}

pub fn translate_tools_to_lark(
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
    parallel_tool_calls: bool,
) -> Result<String, TokenizerError> {
    translate_tools_to_lark_with_ids(
        tools,
        tool_choice,
        parallel_tool_calls,
        TOKEN_TOOL_CALL_OPEN,
        TOKEN_TOOL_CALL_CLOSE,
    )
}

pub fn translate_tools_to_lark_with_ids(
    tools: &[ToolDefinition],
    tool_choice: &ToolChoice,
    parallel_tool_calls: bool,
    tool_call_open_id: i32,
    tool_call_close_id: i32,
) -> Result<String, TokenizerError> {
    let selected = select_and_validate_tools(tools, tool_choice)?;

    let mut builder = XmlLarkBuilder::new();
    let mut call_rules = Vec::with_capacity(selected.len());

    for (idx, tool) in selected.iter().enumerate() {
        let rule_name = format!("tool_call_{idx}");
        let body_expr = builder.compile_tool_parameters(tool)?;
        let rule_rhs = if body_expr.is_empty() {
            let empty_fn = lark_string_literal(&format!(
                "\n<function={}>\n</function>\n",
                tool.function.name
            ));
            format!("<[{tool_call_open_id}]> {empty_fn} <[{tool_call_close_id}]>")
        } else {
            let fn_open = lark_string_literal(&format!("\n<function={}>\n", tool.function.name));
            format!(
                r#"<[{tool_call_open_id}]> {fn_open} {body_expr} "</function>\n" <[{tool_call_close_id}]>"#
            )
        };
        builder.push_rule(rule_name.clone(), rule_rhs);
        call_rules.push(rule_name);
    }

    Ok(builder.finish_tool_calls(&call_rules, parallel_tool_calls))
}

struct ParamExpr {
    expr: String,
    includes_close_tag: bool,
}

struct XmlLarkBuilder {
    writer: LarkGrammarWriter,
    has_xml_str_body: bool,
    has_xml_str_param: bool,
    has_xml_param_name: bool,
}

impl XmlLarkBuilder {
    fn new() -> Self {
        Self {
            writer: LarkGrammarWriter::new(),
            has_xml_str_body: false,
            has_xml_str_param: false,
            has_xml_param_name: false,
        }
    }

    fn alloc_id(&mut self) -> usize {
        self.writer.alloc_id()
    }

    fn push_rule(&mut self, name: String, rhs: String) {
        self.writer.push_rule(name, rhs);
    }

    fn push_terminal(&mut self, name: String, rhs: String) {
        self.writer.push_terminal(name, rhs);
    }

    fn finish_tool_calls(self, call_rules: &[String], parallel_tool_calls: bool) -> String {
        self.writer
            .finish_tool_calls(call_rules, parallel_tool_calls)
    }

    fn ensure_xml_str_body(&mut self) -> &'static str {
        if !self.has_xml_str_body {
            self.has_xml_str_body = true;
            // Matches any valid UTF-8 text (including empty string, multiline code, and
            // indentation) that does not contain the closing `</parameter>` delimiter.
            self.push_terminal(
                "XML_STR_BODY".to_owned(),
                r#"/(?s:.*)/ & ~(/(?s:.*)/ "</parameter>" /(?s:.*)/)"#.to_owned(),
            );
        }
        "XML_STR_BODY"
    }

    fn ensure_xml_str_param(&mut self) -> &'static str {
        if !self.has_xml_str_param {
            self.has_xml_str_param = true;
            let base = self.ensure_xml_str_body();
            self.push_rule(
                r#"xml_str_param[suffix="\n</parameter>\n"]"#.to_owned(),
                base.to_owned(),
            );
        }
        "xml_str_param"
    }

    fn xml_str_param_expr(&mut self) -> ParamExpr {
        ParamExpr {
            expr: self.ensure_xml_str_param().to_owned(),
            includes_close_tag: true,
        }
    }

    fn ensure_xml_param_name(&mut self) -> &'static str {
        if !self.has_xml_param_name {
            self.has_xml_param_name = true;
            self.push_terminal(
                "XML_PARAM_NAME".to_owned(),
                "/[A-Za-z_][A-Za-z0-9_.-]*/".to_owned(),
            );
        }
        "XML_PARAM_NAME"
    }

    fn compile_tool_parameters(&mut self, tool: &ToolDefinition) -> Result<String, TokenizerError> {
        let Some((_, obj)) = validate_tool_parameters_object(tool)? else {
            return Ok(String::new());
        };
        let props_map = parse_object_properties(obj)?;
        let (required_set, required_order) = parse_required_keys(obj)?;
        let ordered_keys = collect_object_keys_in_order(obj, props_map, &required_order)?;

        let mut parts: Vec<String> = Vec::with_capacity(ordered_keys.len() + 1);
        for key in ordered_keys {
            validate_param_name(key)?;
            let val = match props_map.and_then(|m| m.get(key)) {
                Some(schema) => self.compile_param_value(schema, obj)?,
                None => self.xml_str_param_expr(),
            };
            let open_tag = lark_string_literal(&format!("<parameter={key}>\n"));
            let param_expr = format_xml_param_expr(&open_tag, &val);
            if required_set.contains(key) {
                parts.push(param_expr);
            } else {
                parts.push(format!("({param_expr})?"));
            }
        }

        let no_declared_keys = props_map.is_none() && required_set.is_empty();
        if let Some(extra) = resolve_extra_param_schema(obj, no_declared_keys)? {
            let extra_val = self.compile_param_value(&extra, obj)?;
            let name_t = self.ensure_xml_param_name();
            let extra_rule = format!("extra_param_{}", self.alloc_id());
            let open_prefix = format!(r#""<parameter=" {name_t} ">\n""#);
            let extra_rhs = format_xml_param_expr(&open_prefix, &extra_val);
            self.push_rule(extra_rule.clone(), extra_rhs);
            parts.push(format!("{extra_rule}*"));
        }

        Ok(parts.join(" "))
    }

    fn compile_param_value(
        &mut self,
        schema: &serde_json::Value,
        root_obj: &serde_json::Map<String, serde_json::Value>,
    ) -> Result<ParamExpr, TokenizerError> {
        match schema {
            serde_json::Value::Bool(true) => return Ok(self.xml_str_param_expr()),
            serde_json::Value::Bool(false) => {
                return Err(TokenizerError::BadRequest(
                    "unsatisfiable boolean parameter schema 'false'".into(),
                ));
            }
            serde_json::Value::Object(_) => {}
            _ => {
                return Err(TokenizerError::BadRequest(
                    "parameter schema must be a JSON object or boolean".into(),
                ));
            }
        }

        let obj = schema.as_object().expect("checked object");
        if obj.is_empty() {
            return Ok(self.xml_str_param_expr());
        }

        if let Some(const_val) = obj.get("const")
            && let Some(s) = const_val.as_str()
        {
            if s.contains("</parameter>") {
                return Err(TokenizerError::BadRequest(
                    "string const parameter value cannot contain '</parameter>'".into(),
                ));
            }
            return Ok(ParamExpr {
                expr: lark_string_literal(s),
                includes_close_tag: false,
            });
        }

        if let Some(enum_val) = obj.get("enum")
            && let Some(items) = enum_val.as_array()
            && !items.is_empty()
            && items.iter().all(serde_json::Value::is_string)
        {
            return self.compile_string_enum(items);
        }

        let has_combinator = obj.contains_key("$ref")
            || obj.contains_key("anyOf")
            || obj.contains_key("oneOf")
            || obj.contains_key("allOf")
            || obj.contains_key("const")
            || obj.contains_key("enum");

        if !has_combinator {
            if let Some(ty) = obj.get("type") {
                if ty.as_str() == Some("string") {
                    let nullable = obj
                        .get("nullable")
                        .and_then(serde_json::Value::as_bool)
                        .unwrap_or(false);
                    return self.compile_string_param(obj, nullable);
                }
                if is_nullable_string_type_array(ty) {
                    return self.compile_string_param(obj, true);
                }
            } else if obj.contains_key("minLength")
                || obj.contains_key("maxLength")
                || obj.contains_key("pattern")
            {
                return self.compile_string_param(obj, false);
            }
        }

        // Non-string parameters use llguidance's native `%json { ... }` subgrammar so numbers,
        // integers, booleans, arrays, nested objects, `$ref`, and combinators are validated
        // faithfully.
        let mut effective = obj.clone();
        for defs_key in ["$defs", "definitions"] {
            if !effective.contains_key(defs_key)
                && let Some(defs) = root_obj.get(defs_key)
            {
                effective.insert(defs_key.to_owned(), defs.clone());
            }
        }
        let json_spec = canonical_json_string(&serde_json::Value::Object(effective))?;
        let rule = format!("json_param_{}", self.alloc_id());
        self.push_rule(rule.clone(), format!("%json {json_spec}"));
        Ok(ParamExpr {
            expr: rule,
            includes_close_tag: false,
        })
    }

    fn compile_string_enum(
        &mut self,
        items: &[serde_json::Value],
    ) -> Result<ParamExpr, TokenizerError> {
        let mut seen = HashSet::with_capacity(items.len());
        let mut has_empty = false;
        let mut non_empty = Vec::new();
        for item in items {
            let s = item.as_str().expect("checked string");
            if s.contains("</parameter>") {
                return Err(TokenizerError::BadRequest(
                    "string enum parameter value cannot contain '</parameter>'".into(),
                ));
            }
            if !seen.insert(s) {
                continue;
            }
            if s.is_empty() {
                has_empty = true;
            } else {
                non_empty.push(lark_string_literal(s));
            }
        }
        match (has_empty, non_empty.is_empty()) {
            (true, true) => Ok(ParamExpr {
                expr: r#""""#.to_owned(),
                includes_close_tag: false,
            }),
            (false, false) => {
                let id = self.alloc_id();
                let term = format!("XML_ENUM_{id}");
                let rule = format!("xml_enum_{id}");
                self.push_terminal(term.clone(), non_empty.join(" | "));
                self.push_rule(format!(r#"{rule}[suffix="\n</parameter>\n"]"#), term);
                Ok(ParamExpr {
                    expr: rule,
                    includes_close_tag: true,
                })
            }
            (true, false) => {
                let id = self.alloc_id();
                let term = format!("XML_ENUM_{id}");
                let rule = format!("xml_enum_{id}");
                self.push_terminal(term.clone(), non_empty.join(" | "));
                self.push_rule(
                    format!(r#"{rule}[suffix="\n</parameter>\n"]"#),
                    format!(r#""" | {term}"#),
                );
                Ok(ParamExpr {
                    expr: rule,
                    includes_close_tag: true,
                })
            }
            (false, true) => unreachable!("checked non-empty enum"),
        }
    }

    fn compile_string_param(
        &mut self,
        obj: &serde_json::Map<String, serde_json::Value>,
        nullable: bool,
    ) -> Result<ParamExpr, TokenizerError> {
        let (pat_rx, len_rx) = match parse_string_lark_constraint(obj)? {
            StringLarkConstraint::EmptyOnly => {
                return Ok(ParamExpr {
                    expr: if nullable {
                        r#"("" | "null")"#.to_owned()
                    } else {
                        r#""""#.to_owned()
                    },
                    includes_close_tag: false,
                });
            }
            StringLarkConstraint::Regexes { pat_rx, len_rx } => (pat_rx, len_rx),
        };

        if pat_rx.is_none() && len_rx.is_none() {
            return Ok(self.xml_str_param_expr());
        }

        let base = self.ensure_xml_str_body();
        let conj = match (pat_rx, len_rx) {
            (Some(p), None) => format!("{base} & {p}"),
            (None, Some(l)) => format!("{base} & {l}"),
            (Some(p), Some(l)) => format!("{base} & {p} & {l}"),
            (None, None) => unreachable!("handled above"),
        };

        let id = self.alloc_id();
        let term = format!("XML_STR_{id}");
        let term_rhs = if nullable {
            format!(r#"({conj}) | "null""#)
        } else {
            conj
        };
        self.push_terminal(term.clone(), term_rhs);
        let rule = format!("xml_str_param_{id}");
        self.push_rule(format!(r#"{rule}[suffix="\n</parameter>\n"]"#), term);
        Ok(ParamExpr {
            expr: rule,
            includes_close_tag: true,
        })
    }
}

fn format_xml_param_expr(open_prefix: &str, val: &ParamExpr) -> String {
    if val.includes_close_tag {
        format!("{open_prefix} {}", val.expr)
    } else {
        format!(r#"{open_prefix} {} "\n</parameter>\n""#, val.expr)
    }
}

fn resolve_extra_param_schema(
    obj: &serde_json::Map<String, serde_json::Value>,
    no_declared_keys: bool,
) -> Result<Option<serde_json::Value>, TokenizerError> {
    match obj.get("additionalProperties") {
        Some(serde_json::Value::Bool(false)) => Ok(None),
        Some(serde_json::Value::Bool(true)) => Ok(Some(serde_json::Value::Bool(true))),
        Some(s) if s.is_object() => Ok(Some(s.clone())),
        Some(_) => Err(TokenizerError::BadRequest(
            "'additionalProperties' must be a boolean or schema object".into(),
        )),
        None if no_declared_keys => Ok(Some(serde_json::Value::Bool(true))),
        None => Ok(None),
    }
}

fn is_nullable_string_type_array(ty: &serde_json::Value) -> bool {
    let Some(arr) = ty.as_array() else {
        return false;
    };
    arr.len() == 2
        && arr.iter().any(|v| v.as_str() == Some("string"))
        && arr.iter().any(|v| v.as_str() == Some("null"))
}

fn validate_param_name(name: &str) -> Result<(), TokenizerError> {
    if name.is_empty() {
        return Err(TokenizerError::BadRequest(
            "tool parameter name must not be empty".into(),
        ));
    }
    if name
        .bytes()
        .any(|b| b.is_ascii_control() || matches!(b, b'<' | b'>' | b'='))
    {
        return Err(TokenizerError::BadRequest(format!(
            "tool parameter name contains invalid characters: '{name}'"
        )));
    }
    Ok(())
}
