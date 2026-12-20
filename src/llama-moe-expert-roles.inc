// Physical bank/arena order for routed MoE weight families.
// Family mask bits are intentionally independent of this order.
// Keep tensor names and layer/view members tied to named roles.
LLAMA_MOE_EXPERT_ROLE(gate_up, GATE_UP)
LLAMA_MOE_EXPERT_ROLE(gate,    GATE)
LLAMA_MOE_EXPERT_ROLE(up,      UP)
LLAMA_MOE_EXPERT_ROLE(down,    DOWN)
