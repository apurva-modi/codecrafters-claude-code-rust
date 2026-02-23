use async_openai::{Client, config::OpenAIConfig};
use aws_sdk_bedrockruntime::types::{
    ContentBlock, ConversationRole, Message as BedrockMessage,
    Tool, ToolConfiguration, ToolSpecification, ToolInputSchema,
};
use aws_smithy_types::Document;
use clap::Parser;
use serde_json::{Value, json};
use std::env;

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

/// Execute a tool call by name and arguments. Supports "Read" and "Write".
fn execute_tool(name: &str, arguments: &Value) -> Result<String, Box<dyn std::error::Error>> {
    match name {
        "Read" | "read" | "read_file" | "ReadFile" => {
            let file_path = arguments["file_path"]
                .as_str()
                .ok_or("Missing file_path in tool arguments")?;
            eprintln!("Reading file: {}", file_path);
            let contents = std::fs::read_to_string(file_path)?;
            Ok(contents)
        }
        "Write" | "write" | "write_file" | "WriteFile" => {
            let file_path = arguments["file_path"]
                .as_str()
                .ok_or("Missing file_path in Write tool arguments")?;
            let content = arguments["content"]
                .as_str()
                .ok_or("Missing content in Write tool arguments")?;
            eprintln!("Writing to file: {}", file_path);
            if let Some(parent) = std::path::Path::new(file_path).parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(file_path, content)?;
            Ok(format!("Successfully wrote to {}", file_path))
        }
        "Bash" | "bash" | "shell" | "execute" => {
            let command = arguments["command"]
                .as_str()
                .ok_or("Missing command in Bash tool arguments")?;
            eprintln!("Executing command: {}", command);
            let output = std::process::Command::new("sh")
                .arg("-c")
                .arg(command)
                .output()?;
            let stdout = String::from_utf8_lossy(&output.stdout).to_string();
            let stderr = String::from_utf8_lossy(&output.stderr).to_string();
            let mut result = String::new();
            if !stdout.is_empty() {
                result.push_str(&stdout);
            }
            if !stderr.is_empty() {
                if !result.is_empty() {
                    result.push('\n');
                }
                result.push_str(&stderr);
            }
            if result.is_empty() {
                result = format!("Command executed successfully (exit code: {})", output.status.code().unwrap_or(-1));
            }
            Ok(result)
        }
        _ => Err(format!("Unknown tool: {}", name).into()),
    }
}

/// Tool specifications for OpenRouter format
fn tool_specs() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path to the file to read"
                        }
                    },
                    "required": ["file_path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {
                            "type": "string",
                            "description": "The path of the file to write to"
                        },
                        "content": {
                            "type": "string",
                            "description": "The content to write to the file"
                        }
                    },
                    "required": ["file_path", "content"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {
                            "type": "string",
                            "description": "The command to execute"
                        }
                    },
                    "required": ["command"]
                }
            }
        }),
    ]
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let openrouter_api_key = env::var("OPENROUTER_API_KEY").ok();

    let content = if let Some(api_key) = openrouter_api_key {
        call_openrouter(&args.prompt, &api_key).await?
    } else {
        eprintln!("OPENROUTER_API_KEY is not set, falling back to Amazon Bedrock");
        call_bedrock(&args.prompt).await?
    };

    eprintln!("Logs from your program will appear here!");

    print!("{}", content);

    Ok(())
}

async fn call_openrouter(prompt: &str, api_key: &str) -> Result<String, Box<dyn std::error::Error>> {
    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    // Initialize conversation with user prompt
    let mut messages = vec![json!({"role": "user", "content": prompt})];
    let tools = tool_specs();

    // Agent loop
    loop {
        eprintln!("Sending request with {} messages", messages.len());

        let response: Value = client
            .chat()
            .create_byot(json!({
                "messages": messages,
                "model": "anthropic/claude-haiku-4.5",
                "tools": tools
            }))
            .await?;

        eprintln!("OpenRouter response: {}", serde_json::to_string_pretty(&response)?);

        let message = response["choices"][0]["message"].clone();

        // Add the assistant's message to conversation history
        messages.push(message.clone());

        // Check if the response contains tool calls
        let has_tool_calls = message["tool_calls"]
            .as_array()
            .map_or(false, |tc| !tc.is_empty());

        if has_tool_calls {
            let tool_calls = message["tool_calls"].as_array().unwrap();

            for tool_call in tool_calls {
                let tool_call_id = tool_call["id"]
                    .as_str()
                    .ok_or("Missing tool call id")?;
                let function_name = tool_call["function"]["name"]
                    .as_str()
                    .ok_or("Missing function name in tool call")?;
                let arguments_str = tool_call["function"]["arguments"]
                    .as_str()
                    .ok_or("Missing function arguments in tool call")?;
                let arguments: Value = serde_json::from_str(arguments_str)?;

                eprintln!("Executing tool: {} with args: {}", function_name, arguments);

                let result = match execute_tool(function_name, &arguments) {
                    Ok(output) => output,
                    Err(e) => format!("Error executing tool: {}", e),
                };

                // Add tool result to conversation history
                messages.push(json!({
                    "role": "tool",
                    "tool_call_id": tool_call_id,
                    "content": result
                }));
            }
        } else {
            // No tool calls — return the final text content
            let content = message["content"]
                .as_str()
                .unwrap_or("")
                .to_string();
            return Ok(content);
        }
    }
}

async fn call_bedrock(prompt: &str) -> Result<String, Box<dyn std::error::Error>> {
    let model_id = env::var("BEDROCK_MODEL_ID")
        .unwrap_or_else(|_| "us.anthropic.claude-3-5-haiku-20241022-v1:0".to_string());

    let aws_config = aws_config::load_defaults(aws_config::BehaviorVersion::latest()).await;
    let bedrock_client = aws_sdk_bedrockruntime::Client::new(&aws_config);

    // Build the tool configurations
    let read_schema = Document::Object(
        std::collections::HashMap::from([
            ("type".to_string(), Document::String("object".to_string())),
            ("properties".to_string(), Document::Object(
                std::collections::HashMap::from([(
                    "file_path".to_string(),
                    Document::Object(std::collections::HashMap::from([
                        ("type".to_string(), Document::String("string".to_string())),
                        ("description".to_string(), Document::String("The path to the file to read".to_string())),
                    ])),
                )]),
            )),
            ("required".to_string(), Document::Array(vec![
                Document::String("file_path".to_string()),
            ])),
        ]),
    );

    let write_schema = Document::Object(
        std::collections::HashMap::from([
            ("type".to_string(), Document::String("object".to_string())),
            ("properties".to_string(), Document::Object(
                std::collections::HashMap::from([
                    ("file_path".to_string(), Document::Object(std::collections::HashMap::from([
                        ("type".to_string(), Document::String("string".to_string())),
                        ("description".to_string(), Document::String("The path of the file to write to".to_string())),
                    ]))),
                    ("content".to_string(), Document::Object(std::collections::HashMap::from([
                        ("type".to_string(), Document::String("string".to_string())),
                        ("description".to_string(), Document::String("The content to write to the file".to_string())),
                    ]))),
                ]),
            )),
            ("required".to_string(), Document::Array(vec![
                Document::String("file_path".to_string()),
                Document::String("content".to_string()),
            ])),
        ]),
    );

    let read_tool = Tool::ToolSpec(
        ToolSpecification::builder()
            .name("Read")
            .description("Read and return the contents of a file")
            .input_schema(ToolInputSchema::Json(read_schema))
            .build()?,
    );

    let write_tool = Tool::ToolSpec(
        ToolSpecification::builder()
            .name("Write")
            .description("Write content to a file")
            .input_schema(ToolInputSchema::Json(write_schema))
            .build()?,
    );

    let bash_schema = Document::Object(
        std::collections::HashMap::from([
            ("type".to_string(), Document::String("object".to_string())),
            ("properties".to_string(), Document::Object(
                std::collections::HashMap::from([(
                    "command".to_string(),
                    Document::Object(std::collections::HashMap::from([
                        ("type".to_string(), Document::String("string".to_string())),
                        ("description".to_string(), Document::String("The command to execute".to_string())),
                    ])),
                )]),
            )),
            ("required".to_string(), Document::Array(vec![
                Document::String("command".to_string()),
            ])),
        ]),
    );

    let bash_tool = Tool::ToolSpec(
        ToolSpecification::builder()
            .name("Bash")
            .description("Execute a shell command")
            .input_schema(ToolInputSchema::Json(bash_schema))
            .build()?,
    );

    let tool_config = ToolConfiguration::builder()
        .tools(read_tool)
        .tools(write_tool)
        .tools(bash_tool)
        .build()?;

    // Initialize conversation with user prompt
    let initial_message = BedrockMessage::builder()
        .role(ConversationRole::User)
        .content(ContentBlock::Text(prompt.to_string()))
        .build()?;

    let mut conversation: Vec<BedrockMessage> = vec![initial_message];

    // Agent loop
    loop {
        eprintln!("Sending Bedrock request with {} messages", conversation.len());

        let mut request = bedrock_client
            .converse()
            .model_id(&model_id)
            .tool_config(tool_config.clone());

        for msg in &conversation {
            request = request.messages(msg.clone());
        }

        let response = request.send().await?;

        let stop_reason = response.stop_reason();
        eprintln!("Bedrock stop reason: {:?}", stop_reason);

        let output = response.output().ok_or("No output in Bedrock response")?;

        match output {
            aws_sdk_bedrockruntime::types::ConverseOutput::Message(msg) => {
                // Collect tool use blocks and text blocks
                let mut tool_uses: Vec<(String, String, Value)> = Vec::new(); // (tool_use_id, name, arguments)
                let mut text_parts: Vec<String> = Vec::new();

                for block in msg.content() {
                    match block {
                        ContentBlock::ToolUse(tool_use) => {
                            let name = tool_use.name().to_string();
                            let tool_use_id = tool_use.tool_use_id().to_string();
                            let input_doc = tool_use.input();
                            let arguments = document_to_value(input_doc);
                            tool_uses.push((tool_use_id, name, arguments));
                        }
                        ContentBlock::Text(text) => {
                            text_parts.push(text.clone());
                        }
                        _ => {}
                    }
                }

                if tool_uses.is_empty() {
                    // No tool calls — return final text
                    return Ok(text_parts.join(""));
                }

                // Add assistant message to conversation
                conversation.push(msg.clone());

                // Execute each tool and build tool result message
                let mut tool_result_blocks: Vec<ContentBlock> = Vec::new();

                for (tool_use_id, name, arguments) in &tool_uses {
                    eprintln!("Executing Bedrock tool: {} with args: {}", name, arguments);

                    let result = match execute_tool(name, arguments) {
                        Ok(output) => output,
                        Err(e) => format!("Error executing tool: {}", e),
                    };

                    tool_result_blocks.push(ContentBlock::ToolResult(
                        aws_sdk_bedrockruntime::types::ToolResultBlock::builder()
                            .tool_use_id(tool_use_id.as_str())
                            .content(
                                aws_sdk_bedrockruntime::types::ToolResultContentBlock::Text(result)
                            )
                            .build()?,
                    ));
                }

                // Add user message with tool results
                let tool_result_message = BedrockMessage::builder()
                    .role(ConversationRole::User)
                    .set_content(Some(tool_result_blocks))
                    .build()?;

                conversation.push(tool_result_message);
            }
            _ => return Err("Unexpected response type from Bedrock".into()),
        }
    }
}

/// Convert an AWS Document type to serde_json::Value
fn document_to_value(doc: &Document) -> Value {
    match doc {
        Document::Object(map) => {
            let obj: serde_json::Map<String, Value> = map
                .iter()
                .map(|(k, v)| (k.clone(), document_to_value(v)))
                .collect();
            Value::Object(obj)
        }
        Document::Array(arr) => {
            Value::Array(arr.iter().map(document_to_value).collect())
        }
        Document::String(s) => Value::String(s.clone()),
        Document::Number(n) => {
            match n {
                aws_smithy_types::Number::PosInt(i) => Value::Number(serde_json::Number::from(*i)),
                aws_smithy_types::Number::NegInt(i) => Value::Number(serde_json::Number::from(*i)),
                aws_smithy_types::Number::Float(f) => {
                    serde_json::Number::from_f64(*f)
                        .map(Value::Number)
                        .unwrap_or(Value::Null)
                }
            }
        }
        Document::Bool(b) => Value::Bool(*b),
        Document::Null => Value::Null,
    }
}