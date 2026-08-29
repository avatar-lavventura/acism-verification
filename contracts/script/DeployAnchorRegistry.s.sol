// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

import {Script, console} from "forge-std/Script.sol";
import {AnchorRegistry} from "../src/AnchorRegistry.sol";

contract DeployAnchorRegistry is Script {
    function run() external returns (AnchorRegistry) {
        vm.startBroadcast();
        AnchorRegistry registry = new AnchorRegistry();
        vm.stopBroadcast();

        console.log("AnchorRegistry deployed at:", address(registry));
        return registry;
    }
}
