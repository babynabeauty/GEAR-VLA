# Third-party notices for gear-vla-client

GearVLA's NumPy serialization helpers in `gear_vla_client/serialization.py` adapt [OpenPI's msgpack_numpy.py](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/packages/openpi-client/src/openpi_client/msgpack_numpy.py).
The corresponding [OpenPI Apache-2.0 license](licenses/OPENPI_LICENSE.txt) accompanies this distribution. GearVLA renames the function parameter and exposes the helpers used by the lightweight client.

OpenPI attributes the array serialization implementation to [msgpack-numpy](https://github.com/lebedov/msgpack-numpy/tree/20c5e5b4730d910ce3b51433598f978bd5dbb12e).
Copyright (c) 2013-2022, Lev E. Givon. All rights reserved. The full [BSD-3-Clause conditions and disclaimer](licenses/MSGPACK_NUMPY_LICENSE.md) accompany both the client source and wheel.
