# GEAR-VLA Client

gear-vla-client contains the robot-side transport and execution runtime. It
has no Torch or training dependency.

To connect to your model server, install the client and send an observation using the example for your robot. [Single-arm inference](../../docs/remote_inference.md#send-one-observation) · [LIBERO inference](../../docs/remote_inference.md#run-in-the-simulator)

Install with `pip install ./packages/gear-vla-client`. NumPy, SciPy, msgpack,
and websockets are installed automatically. For LIBERO image preprocessing,
use `pip install './packages/gear-vla-client[libero]'` to include TensorFlow;
the generic client does not require it. Run these commands from the repository
root, or install the corresponding wheel in a robot environment.

The runtime separates three interfaces:

- A Policy predicts an action chunk from an observation. WebSocketClient is
  the remote adapter.
- An Agent selects one action for each runtime step. ActionChunkBroker is the
  standard adapter from a chunk policy to an agent.
- An Environment owns robot-specific reset, observation, action execution,
  and termination behavior.

~~~python
from gear_vla_client import ActionChunkBroker, WebSocketClient
from gear_vla_client.runtime import Runtime

policy = WebSocketClient(host="127.0.0.1", port=7000)
runtime = Runtime(
    environment=my_environment,
    agent=ActionChunkBroker(policy, execute_steps=8),
    observers=[my_recorder],
    max_episode_steps=500,
)

result = runtime.run_episode()
policy.close()
~~~

An environment adapter implements `reset()` and `step(action)`. Both methods
return an `EnvironmentState`. [Environment protocol](src/gear_vla_client/runtime/environment.py)

EnvironmentState carries the next observation, termination and truncation
flags, optional success, and adapter-specific info. Runtime observers receive
structured start, step, and end events through a single on_event method.

Runtime max_hz limits wall-clock execution rate for real hardware. It does not
define simulator time or replace an environment's control frequency.

Runtime owns episode execution, not the lifetime of external resources. The
caller closes task-scoped simulators and policy connections after all episodes.
Calling Runtime.stop permanently requests shutdown of that Runtime instance.

The client ships its [third-party notices](THIRD_PARTY_NOTICES.md) and license texts in the source and wheel.
