#pragma once
// PCIe direct-peer preconditions and bulk store/copy probe for TP-EP (adapted from johnfink8/sfnx
// src/peer_probe.{hpp,cu}, src/card_check.hpp and src/model.cpp require_identity_iommu/check_bar1;
// MIT License, Copyright (c) 2026 John Fink).
//
// sfnx's ring writes into the peer card's BAR1 from GPU threads. CUDA allowing peer access is not
// proof the link carries data: BAR1 must cover VRAM and the IOMMU group must be identity (boot
// with iommu=pt). Before committing to PCIe P2P, write 512 KiB from every card into every other
// card and watch every word arrive, both by kernel stores (the decode ring/collective path) and
// by cudaMemcpyPeerAsync (the prompt path). A failure returns false with why; a card that stays
// running/faulted during cleanup ends the process rather than hanging on cudaFree.
#include <string>
#include <vector>

namespace vx::multi {

struct PciePeerProbeRate {
  int from = 0, to = 0;          // device indices passed to probe_pcie_peer_stores (not necessarily card order)
  double kernel_store_us = 0.0;  // median of timed 512 KiB kernel-store runs
  double copy_us = 0.0;          // one cudaMemcpyPeerAsync run, checked not timed distribution
  double kernel_store_gbs() const { return kernel_store_us > 0.0 ? (double)(512u << 10) / (kernel_store_us * 1e3) : 0.0; }
  double copy_gbs() const { return copy_us > 0.0 ? (double)(512u << 10) / (copy_us * 1e3) : 0.0; }
};

// Linux sysfs checks for one card: PCI address readable, IOMMU group identity (if iommu_group link
// exists; absent means no IOMMU in the way), BAR1 covers totalGlobalMem. False on other OSes.
bool pcie_peer_preconditions(int dev, std::string* why);

// Enables are expected to be already done by the caller (cudaDeviceEnablePeerAccess both ways).
// Every directed pair: 2 warm + 7 timed 512 KiB GPU-store probes (median us) plus one copy-engine
// probe, all words checked on the receiver. All probe memory is freed before return. Returns false
// with *why on missing/misplaced words or CUDA errors; faults/stuck streams print and _Exit(1).
bool probe_pcie_peer_stores(const std::vector<int>& devs, std::vector<PciePeerProbeRate>* rates, std::string* why);

}  // namespace vx::multi
