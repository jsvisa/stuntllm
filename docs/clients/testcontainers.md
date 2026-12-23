# The mock under Testcontainers

The image is a plain HTTP server on port 8000, so a generic container is all it takes: expose
the port, wait for `GET /stuntllm/health`, and use the mapped address as the base URL. There is
no stuntllm module for Testcontainers.

Settings go in as [`STUNTLLM_*` variables](../configuration.md#environment-variables), which
releases after 0.2.0 read.

## Python

```python
from testcontainers.core.container import DockerContainer
from testcontainers.core.wait_strategies import HttpWaitStrategy

waiting = HttpWaitStrategy(8000, "/stuntllm/health")
with (
    DockerContainer("jsvisa/stuntllm:latest").with_exposed_ports(8000).waiting_for(waiting) as mock
):
    url = f"http://{mock.get_container_host_ip()}:{mock.get_exposed_port(8000)}"
```

In a Python test there is no need for a container at all: see
[In a test process](../../README.md#in-a-test-process).

## TypeScript

```ts
import { GenericContainer, Wait } from "testcontainers";

const mock = await new GenericContainer("jsvisa/stuntllm:latest")
  .withExposedPorts(8000)
  .withWaitStrategy(Wait.forHttp("/stuntllm/health", 8000))
  .start();
const url = `http://${mock.getHost()}:${mock.getMappedPort(8000)}`;
// ... your tests
await mock.stop();
```

## Go

```go
import (
	"github.com/testcontainers/testcontainers-go"
	"github.com/testcontainers/testcontainers-go/wait"
)

mock, err := testcontainers.Run(ctx, "jsvisa/stuntllm:latest",
	testcontainers.WithExposedPorts("8000/tcp"),
	testcontainers.WithWaitStrategy(wait.ForHTTP("/stuntllm/health").WithPort("8000/tcp")),
)
defer func() { _ = testcontainers.TerminateContainer(mock) }()
url, err := mock.PortEndpoint(ctx, "8000/tcp", "http")
```

## Java

```java
import org.testcontainers.containers.GenericContainer;
import org.testcontainers.containers.wait.strategy.Wait;

try (GenericContainer<?> mock = new GenericContainer<>("jsvisa/stuntllm:latest")
        .withExposedPorts(8000)
        .waitingFor(Wait.forHttp("/stuntllm/health"))) {
    mock.start();
    String url = "http://" + mock.getHost() + ":" + mock.getMappedPort(8000);
}
```

---

The Python (`testcontainers` 4.15.0), TypeScript (12.2.3) and Go (v0.45.0) recipes were run on
2026-12-23 against an image built from a checkout. **The Java recipe was not run.**
