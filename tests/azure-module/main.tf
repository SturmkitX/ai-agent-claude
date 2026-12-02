provider "azurerm" {
  features {}
}

resource "azurerm_resource_group" "example" {
  name     = "${var.resource_group_name}"
  location = var.location
}

resource "azurerm_virtual_network" "example" {
  name                = "${var.vnet_name}"
  resource_group_name = azurerm_resource_group.example.name
  location            = azurerm_resource_group.example.location
  address_space       = [var.address_space]

  subnet {
    name         = "default"
    address_prefix = "${var.address_space[0]}"
  }
}

resource "azurerm_storage_account" "example" {
  name                     = "${var.storage_account_name}"
  resource_group_name      = azurerm_resource_group.example.name
  location                 = azurerm_resource_group.example.location
  account_tier             = var.account_tier
  account_replication_type = var.account_replication_type
  account_kind             = var.account_kind
}

resource "azurerm_private_endpoint" "example" {
  name                = "${var.private_endpoint_name}"
  location            = azurerm_resource_group.example.location
  resource_group_name = azurerm_resource_group.example.name

  subnet_id = azurerm_virtual_network.example.id

  private_connection_resource_ids = [
    azurerm_private_connection.example.id,
  ]

  custom_dns_name = "${var.storage_account_name}.private.core.windows.net"
  private_connection_resource_type = "Storage"
}

resource "azurerm_private_connection" "example" {
  name                = "${var.private_connection_name}"
  location            = azurerm_resource_group.example.location
  resource_group_name = azurerm_resource_group.example.name
  subnet_id           = azurerm_virtual_network.example.id

  private_service_connection_properties {
    description = "Private connection for storage account"

    resource_id = azurerm_storage_account.example.id
    is_manual_action_required = false
  }
}

output "resource_group_name" {
  value = azurerm_resource_group.example.name
}

output "vnet_name" {
  value = azurerm_virtual_network.example.name
}

output "storage_account_name" {
  value = azurerm_storage_account.example.name
}

output "private_endpoint_name" {
  value = azurerm_private_endpoint.example.name
}