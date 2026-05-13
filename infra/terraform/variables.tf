variable "aws_region" {
  description = "AWS region to deploy into"
  type        = string
  default     = "us-east-1"
}

variable "environment" {
  description = "Deployment environment (dev | staging | prod)"
  type        = string
  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be dev, staging, or prod"
  }
}

variable "project_name" {
  description = "Short project identifier used as resource name prefix"
  type        = string
  default     = "food-delivery-ops"
}

variable "api_cpu" {
  description = "ECS Fargate CPU units for the API task (256 / 512 / 1024 / 2048 / 4096)"
  type        = number
  default     = 512
}

variable "api_memory" {
  description = "ECS Fargate memory (MiB) for the API task"
  type        = number
  default     = 1024
}
