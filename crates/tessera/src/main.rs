use tessera::execute_full_verification;
use tessera_core::TesseraResult;

#[tokio::main]
async fn main() -> TesseraResult<()> {
  let summary = execute_full_verification(40).await?;
  let pretty = serde_json::to_string_pretty(&summary)?;
  println!("{pretty}");
  Ok(())
}
