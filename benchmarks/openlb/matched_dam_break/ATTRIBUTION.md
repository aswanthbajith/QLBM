# Attribution and licensing

The OpenLB C++ case is a closed-tank adaptation of OpenLB's `contactAngle2d`
multiphase example at revision
[`ce15606cec50a49a8bd56308038567f21d1adfd7`](https://gitlab.com/openlb/release/-/tree/ce15606cec50a49a8bd56308038567f21d1adfd7).
The upstream sample header credits Michael Rennick and Tim Bingert. The local
adaptation preserves that notice and adds a dated modification notice.

The C++ case is distributed under GNU GPL version 2 or later as stated in its
source header. A complete GPL version 2 text is in `OPENLB_LICENSE.txt`. The
OpenLB library itself is not vendored; build it from the pinned official
checkout following `README.md`. The Python comparison and plotting scripts
are separate benchmark utilities in the QLBM repository.
