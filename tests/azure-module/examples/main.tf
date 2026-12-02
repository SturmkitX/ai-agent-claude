terraform {
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.0"
    }
  }
}

provider "azurerm" {
  features {}

  subscription_id = "<your-subscription-id>"
  tenant_id       = "<your-tenant-id>"
}

module "azure_infrastructure" {
  source = "./.."

  location                 = "<your-region>"
  resource_group_name      = "<your-resource-group-name>"
  vnet_name                = "<your-vnet-name>"
  address_space            = ["10.0.0.0/16"]
  storage_account_name     = "<your-storage-account-name>"
  account_tier             = "Standard_LRS"
  account_replication_type = "LRS"
  account_kind             = "Storage"
  private_endpoint_name    = "<your-private-endpoint-name>"
  private_connection_name  = "<your-private-connection-name>"
}
