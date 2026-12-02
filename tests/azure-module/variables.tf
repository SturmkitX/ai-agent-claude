variable "location" {
  description = "Azure region where the resource group and resources will be deployed"
  type        = string
}

variable "resource_group_name" {
  description = "Name of the resource group"
  type        = string
}

variable "vnet_name" {
  description = "Name of the virtual network"
  type        = string
}

variable "address_space" {
  description = "Address space for the virtual network"
  type        = list(string)
  default     = ["10.0.0.0/16"]
}

variable "storage_account_name" {
  description = "Name of the storage account"
  type        = string
}

variable "account_tier" {
  description = "Tier for the storage account"
  type        = string
  default     = "Standard_LRS"
}

variable "account_replication_type" {
  description = "Replication type for the storage account"
  type        = string
  default     = "LRS"
}

variable "account_kind" {
  description = "Kind for the storage account"
  type        = string
  default     = "Storage"
}

variable "private_endpoint_name" {
  description = "Name of the private endpoint"
  type        = string
}

variable "private_connection_name" {
  description = "Name of the private connection"
  type        = string
}
