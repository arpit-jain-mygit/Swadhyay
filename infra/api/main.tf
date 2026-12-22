# The Swadhyay API: a private S3 bucket for the document store, and a Lambda with a public Function URL.
# Terraform creates them once. The deploy workflow uploads the code and the settings,
# so the Claude API key is never stored in Terraform state.

data "aws_caller_identity" "current" {}

locals {
  account_id   = data.aws_caller_identity.current.account_id
  name         = "${var.site_name}-${var.environment}"
  store_bucket = "${var.site_name}-${var.environment}-store-${local.account_id}-${var.region}"
  store_key    = "store.json"
}

# ---------------------------------------------------------------------------
# Document store: one JSON object holding all ingested documents. Private.
# ---------------------------------------------------------------------------
resource "aws_s3_bucket" "store" {
  bucket = local.store_bucket
}

resource "aws_s3_bucket_public_access_block" "store" {
  bucket                  = aws_s3_bucket.store.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_versioning" "store" {
  bucket = aws_s3_bucket.store.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "store" {
  bucket = aws_s3_bucket.store.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

# ---------------------------------------------------------------------------
# The role the Lambda runs as: logs, and the document store only
# ---------------------------------------------------------------------------
resource "aws_iam_role" "api" {
  name = "${local.name}-api-exec"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "api_logs" {
  role       = aws_iam_role.api.name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
}

resource "aws_iam_role_policy" "api" {
  name = "document-store"
  role = aws_iam_role.api.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = "${aws_s3_bucket.store.arn}/${local.store_key}"
      },
      {
        # Needed so a missing store.json answers NoSuchKey (empty store) instead of AccessDenied
        Effect   = "Allow"
        Action   = "s3:ListBucket"
        Resource = aws_s3_bucket.store.arn
      },
    ]
  })
}

# ---------------------------------------------------------------------------
# The Lambda. Created with a placeholder; the deploy workflow uploads the real code.
# ---------------------------------------------------------------------------
data "archive_file" "placeholder" {
  type        = "zip"
  output_path = "${path.module}/.placeholder.zip"
  source {
    filename = "app/lambda_handler.py"
    content  = "def handler(event, context):\n    return {'statusCode': 503, 'body': 'Not deployed yet'}\n"
  }
}

# Made before the Lambda, so its logs land here with a retention limit
resource "aws_cloudwatch_log_group" "api" {
  name              = "/aws/lambda/${local.name}-api"
  retention_in_days = 30
}

resource "aws_lambda_function" "api" {
  function_name = "${local.name}-api"
  role          = aws_iam_role.api.arn
  runtime       = "python3.12"
  architectures = ["x86_64"]
  handler       = "app.lambda_handler.handler"
  timeout       = 60 # Claude answers can take a while
  memory_size   = 512
  filename      = data.archive_file.placeholder.output_path

  environment {
    variables = {
      RAG_S3_BUCKET = aws_s3_bucket.store.id
      RAG_S3_KEY    = local.store_key
    }
  }

  # The workflow owns the code and the settings (ALLOWED_ORIGINS, ANTHROPIC_API_KEY must not be in Terraform state)
  lifecycle {
    ignore_changes = [filename, source_code_hash, environment]
  }

  depends_on = [aws_cloudwatch_log_group.api]
}

# Public URL. Access is open; the app's own checks and the Claude key protect it.
resource "aws_lambda_function_url" "api" {
  function_name      = aws_lambda_function.api.function_name
  authorization_type = "NONE"
}

# Both are needed for a public Function URL (same as Vaiyavratti's API)
resource "aws_lambda_permission" "public_url" {
  statement_id           = "public-url"
  action                 = "lambda:InvokeFunctionUrl"
  function_name          = aws_lambda_function.api.function_name
  principal              = "*"
  function_url_auth_type = "NONE"
}

resource "aws_lambda_permission" "public_invoke" {
  statement_id  = "public-invoke"
  action        = "lambda:InvokeFunction"
  function_name = aws_lambda_function.api.function_name
  principal     = "*"
}

# ---------------------------------------------------------------------------
# What the deploy role may do here: update this Lambda only.
# Added as its own inline policy on the role made in ../deploy.
# ---------------------------------------------------------------------------
resource "aws_iam_role_policy" "deploy" {
  name = "api"
  role = var.deploy_role_name
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "lambda:GetFunction", "lambda:GetFunctionConfiguration", "lambda:GetFunctionUrlConfig",
        "lambda:UpdateFunctionCode", "lambda:UpdateFunctionConfiguration",
      ]
      Resource = aws_lambda_function.api.arn
    }]
  })
}
