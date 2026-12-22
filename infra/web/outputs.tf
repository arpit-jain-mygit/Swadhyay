output "bucket_name" {
  description = "Bucket the deploy workflow uploads the site to"
  value       = aws_s3_bucket.site.id
}

output "distribution_id" {
  description = "CloudFront distribution ID (used for cache invalidation)"
  value       = aws_cloudfront_distribution.site.id
}

output "site_url" {
  description = "Public URL of the site"
  value       = "https://${aws_cloudfront_distribution.site.domain_name}"
}
