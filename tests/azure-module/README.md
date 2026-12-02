# Azure Infrastructure Module

This Terraform module creates an Azure infrastructure with:

- Resource Group
- Virtual Network (VNet)
- Storage Account
- Private Link for the Storage Account

## Quick Start

Copy the `examples/main.tf` file to your project directory and update the placeholder values:

- `<your-subscription-id>`
- `<your-tenant-id>`
- `<your-region>`
- `<your-resource-group-name>`
- `<your-vnet-name>`
- `<your-storage-account-name>`
- `<your-private-endpoint-name>`
- `<your-private-connection-name>`

## Requirements

- Terraform >= 1.0.0
- AzureRM Provider >= 3.0.0

## Variables

| Name | Type | Default | Description |
|------|------|---------|-------------|
| `location` | `string` | `null` | Azure region |
| `resource_group_name` | `string` | `null` | Resource group name |
| `vnet_name` | `string` | `null` | Virtual network name |
| `address_space` | `list(string)` | `"["10.0.0.0/16"]"` | VNet address space |
| `storage_account_name` | `string` | `null` | Storage account name |
| `account_tier` | `string` | `"Standard_LRS"` | Storage account tier |
| `account_replication_type` | `string` | `"LRS"` | Replication type |
| `account_kind` | `string` | `"Storage"` | Storage account kind |
| `private_endpoint_name` | `string` | `null` | Private endpoint name |
| `private_connection_name` | `string` | `null` | Private connection name |

## Outputs

- `resource_group_name` - Name of the resource group
- `virtual_network_name` - Name of the virtual network
- `virtual_network_id` - ID of the virtual network
- `storage_account_name` - Name of the storage account
- `storage_account_id` - ID of the storage account
- `private_endpoint_name` - Name of the private endpoint
- `private_endpoint_id` - ID of the private endpoint
- `private_connection_name` - Name of the private connection
- `private_connection_id` - ID of the private connection

## License

MIT
