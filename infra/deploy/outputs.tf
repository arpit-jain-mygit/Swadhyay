output "deploy_role_arn" {
  description = "Put this in the repo variable AWS_DEPLOY_ROLE_ARN in both GitHub repos"
  value       = aws_iam_role.deploy.arn
}
