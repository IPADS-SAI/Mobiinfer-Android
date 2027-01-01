#ifndef HTP_CAPS_H
#define HTP_CAPS_H

// Capabilities advertised by the HTP skel through htp_iface_capabilities().
// Add new capability bits here; old skels report no capabilities.
//
// Bit 0 is HTP_CAP_BIT_Q3K_COMPACT (htp/htp-ops.h, device side). Keep this
// namespace shared by host and skel: a bit must mean the same thing on both
// sides or a host that supports one feature enables another.
enum htp_capability {
    HTP_CAP_ROWNORM = (1u << 1),
    HTP_CAP_Q4_DSP_BOUNDARY = (1u << 2),
    HTP_CAP_Q4_BOUNDARY_STEPS = (1u << 3),
    HTP_CAP_MOE_MAP_SLOTS = (1u << 4),
    HTP_CAP_RESIDUAL_PROJ = (1u << 5),
    HTP_CAP_DSPARK_ADD_ARGMAX = (1u << 6),
};

#endif // HTP_CAPS_H
