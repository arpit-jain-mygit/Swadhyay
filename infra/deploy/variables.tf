variable "region" {
  description = "AWS region"
  type        = string
  default     = "ap-south-1"
}

variable "deploy_role_name" {
  description = "Name of the GitHub Actions deploy role for Swadhyay"
  type        = string
  default     = "swadhyay-deploy"
}

variable "github_owner" {
  description = "GitHub account that owns the repos"
  type        = string
  default     = "arpit-jain-mygit"
}

variable "github_owner_id" {
  description = "Numeric GitHub account ID (used in the OIDC subject)"
  type        = string
  default     = "250862261"
}

variable "api_repo_id" {
  description = "Numeric GitHub ID of the Swadhyay repo"
  type        = string
  default     = "1506609240"
}

variable "ui_repo_id" {
  description = "Numeric GitHub ID of the Swadhyay-UI repo"
  type        = string
  default     = "1506618536"
}
