output "resource_group_name" {
  description = "Name of the resource group"
  value       = azurerm_resource_group.example.name
}

output "virtual_network_name" {
  description = "Name of the virtual network"
  value       = azurerm_virtual_network.example.name
}

output "virtual_network_id" {
  description = "ID of the virtual network"
  value       = azurerm_virtual_network.example.id
}

output "storage_account_name" {
  description = "Name of the storage account"
  value       = azurerm_storage_account.example.name
}

output "storage_account_id" {
  description = "ID of the storage account"
  value       = azurerm_storage_account.example.id
}

output "private_endpoint_name" {
  description = "Name of the private endpoint"
  value       = azurerm_private_endpoint.example.name
}

output "private_endpoint_id" {
  description = "ID of the private endpoint"
  value       = azurerm_private_endpoint.example.id
}

output "private_connection_name" {
  description = "Name of the private connection"
  value       = azurerm_private_connection.example.name
}

output "private_connection_id" {
  description = "ID of the private connection"
  value       = azurerm_private_connection.example.id
}
