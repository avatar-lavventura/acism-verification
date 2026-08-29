// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import {Script, console} from "forge-std/Script.sol";
import {AnchorRegistryV2} from "../src/AnchorRegistryV2.sol";

contract DeployAnchorRegistryV2 is Script {
    function run() external returns (AnchorRegistryV2) {
        vm.startBroadcast();
        AnchorRegistryV2 registry = new AnchorRegistryV2();
        vm.stopBroadcast();

        console.log("AnchorRegistryV2 deployed at:", address(registry));
        return registry;
    }
}
