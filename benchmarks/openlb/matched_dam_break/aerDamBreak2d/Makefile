# Copy this case into examples/multiComponent/aerDamBreak2d in the separate
# OpenLB checkout. Refuse to build against an unpinned OpenLB source revision.
EXAMPLE = aerDamBreak2d
OLB_ROOT := ../../..
PINNED_OPENLB_REV := ce15606cec50a49a8bd56308038567f21d1adfd7
ACTUAL_OPENLB_REV := $(shell git -C "$(OLB_ROOT)" rev-parse HEAD 2>/dev/null)
ifneq ($(ACTUAL_OPENLB_REV),$(PINNED_OPENLB_REV))
$(error Expected OpenLB $(PINNED_OPENLB_REV), found $(ACTUAL_OPENLB_REV))
endif

include $(OLB_ROOT)/default.mk
