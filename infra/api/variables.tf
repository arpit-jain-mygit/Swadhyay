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
  description = "Short name used in resource names"
  type        = string
  default     = "swadhyay"
}

variable "ui_origin" {
  description = "Origin of the Swadhyay-UI site, allowed to post large PDFs to the uploads bucket"
  type        = string
  default     = "https://d3st9l26c8mhqz.cloudfront.net"
}

variable "deploy_role_name" {
  description = "The GitHub Actions deploy role made in ../deploy"
  type        = string
  default     = "swadhyay-deploy"
}
