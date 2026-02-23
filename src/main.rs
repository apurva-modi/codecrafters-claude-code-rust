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

    // You can use print statements as follows for debugging, they'll be visible when running tests.
    eprintln!("Logs from your program will appear here!");

    println!("{}", content);

    Ok(())
}

async fn call_openrouter(prompt: &str, api_key: &str) -> Result<String, Box<dyn std::error::Error>> {
    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    let response: Value = client
        .chat()
        .create_byot(json!({
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "model": "anthropic/claude-haiku-4.5",
            "tools": [
                {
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
                }
            ]
        }))
        .await?;

    let content = response["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("")
        .to_string();

    Ok(content)
}

async fn call_bedrock(prompt: &str) -> Result<String, Box<dyn std::error::Error>> {
    let model_id = env::var("BEDROCK_MODEL_ID")
        .unwrap_or_else(|_| "us.anthropic.claude-3-5-haiku-20241022-v1:0".to_string());

    let aws_config = aws_config::load_defaults(aws_config::BehaviorVersion::latest()).await;
    let bedrock_client = aws_sdk_bedrockruntime::Client::new(&aws_config);

    // Build the tool input schema as a Document
    let tool_schema = Document::Object(
        std::collections::HashMap::from([
            (
                "type".to_string(),
                Document::String("object".to_string()),
            ),
            (
                "properties".to_string(),
                Document::Object(
                    std::collections::HashMap::from([(
                        "file_path".to_string(),
                        Document::Object(
                            std::collections::HashMap::from([
                                (
                                    "type".to_string(),
                                    Document::String("string".to_string()),
                                ),
                                (
                                    "description".to_string(),
                                    Document::String(
                                        "The path to the file to read".to_string(),
                                    ),
                                ),
                            ]),
                        ),
                    )]),
                ),
            ),
            (
                "required".to_string(),
                Document::Array(vec![
                    Document::String("file_path".to_string()),
                ]),
            ),
        ]),
    );

    let read_tool = Tool::ToolSpec(
        ToolSpecification::builder()
            .name("Read")
            .description("Read and return the contents of a file")
            .input_schema(ToolInputSchema::Json(tool_schema))
            .build()?,
    );

    let tool_config = ToolConfiguration::builder()
        .tools(read_tool)
        .build()?;

    let message = BedrockMessage::builder()
        .role(ConversationRole::User)
        .content(ContentBlock::Text(prompt.to_string()))
        .build()?;

    let response = bedrock_client
        .converse()
        .model_id(&model_id)
        .messages(message)
        .tool_config(tool_config)
        .send()
        .await?;

    // Extract text content from the response
    let output = response.output().ok_or("No output in Bedrock response")?;
    match output {
        aws_sdk_bedrockruntime::types::ConverseOutput::Message(msg) => {
            let mut text_parts = Vec::new();
            for block in msg.content() {
                if let ContentBlock::Text(text) = block {
                    text_parts.push(text.clone());
                }
            }
            Ok(text_parts.join(""))
        }
        _ => Err("Unexpected response type from Bedrock".into()),
    }
}