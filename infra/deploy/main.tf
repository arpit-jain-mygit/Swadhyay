# The GitHub Actions role both Swadhyay repos use to deploy (no AWS keys in GitHub).
# The OIDC provider already exists in this account (shared with Vaiyavratti).
# api/ and web/ add their own inline policies to this role.

data "aws_caller_identity" "current" {}

locals {
  account_id = data.aws_caller_identity.current.account_id
  oidc_arn   = "arn:aws:iam::${local.account_id}:oidc-provider/token.actions.githubusercontent.com"
}

resource "aws_iam_role" "deploy" {
  name = var.deploy_role_name

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Federated = local.oidc_arn }
      Action    = "sts:AssumeRoleWithWebIdentity"
      Condition = {
        StringEquals = { "token.actions.githubusercontent.com:aud" = "sts.amazonaws.com" }
        # Only the main branch of these two repos may deploy
        StringLike = {
          "token.actions.githubusercontent.com:sub" = [
            "repo:${var.github_owner}@${var.github_owner_id}/Swadhyay@${var.api_repo_id}:ref:refs/heads/main",
            "repo:${var.github_owner}@${var.github_owner_id}/Swadhyay-UI@${var.ui_repo_id}:ref:refs/heads/main",
          ]
        }
      }
    }]
  })
}
