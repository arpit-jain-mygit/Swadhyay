output "function_name" {
  description = "The Lambda the deploy workflow updates"
  value       = aws_lambda_function.api.function_name
}

output "api_url" {
  description = "Public URL of the API"
  value       = aws_lambda_function_url.api.function_url
}

output "store_bucket" {
  description = "Bucket holding the document store"
  value       = aws_s3_bucket.store.id
}
