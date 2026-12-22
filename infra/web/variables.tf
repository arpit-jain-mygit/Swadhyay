variable "region" {
  description = "AWS region"
  type        = string
  default     = "ap-south-1"
}

variable "environment" {
  description = "Environment name used in resource names and tags"
  type        = string
  default     = "dev"
}

variable "site_name" {
  description = "Short name for the site. The bucket is named <site_name>-<environment>-<account>-<region>"
  type        = string
  default     = "swadhyay-ui"
}

variable "deploy_role_name" {
  description = "The GitHub Actions deploy role made in ../deploy"
  type        = string
  default     = "swadhyay-deploy"
}
