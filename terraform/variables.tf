variable "region" {
  description = "AWS region (Singapore is closest to Kuala Lumpur; eu-central-1 is Frankfurt)"
  type        = string
  default     = "ap-southeast-1"
}

variable "name" {
  description = "Name for the cluster and related resources"
  type        = string
  default     = "turboguard"
}

variable "kubernetes_version" {
  type    = string
  default = "1.33"
}

variable "node_instance_types" {
  description = "Small instances are enough; Spot keeps the demo cheap"
  type        = list(string)
  default     = ["t3.medium", "t3a.medium"]
}
