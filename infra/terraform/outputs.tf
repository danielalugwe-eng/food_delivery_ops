output "ecr_repository_url" {
  description = "ECR repository URL for the API image"
  value       = aws_ecr_repository.api.repository_url
}

output "artifacts_bucket_name" {
  description = "S3 bucket for model artifacts"
  value       = aws_s3_bucket.artifacts.bucket
}

output "data_lake_bucket_name" {
  description = "S3 data-lake bucket"
  value       = aws_s3_bucket.data_lake.bucket
}

output "ecs_cluster_name" {
  description = "ECS cluster name"
  value       = aws_ecs_cluster.main.name
}
