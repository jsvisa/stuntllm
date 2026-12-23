# The AWS SDKs on the mock

Run the mock (`docker run --rm -p 8000:8000 jsvisa/stuntllm:latest`, or `uvx stuntllm`) and
move the Bedrock client's endpoint to it. The mock checks no credential, but Bedrock's routes
want an `Authorization` header of SigV4's form, so the SDK needs some key pair and a region.

## By environment variable

```sh
export AWS_ENDPOINT_URL_BEDROCK_RUNTIME=http://127.0.0.1:8000  # Converse, InvokeModel
export AWS_ENDPOINT_URL_BEDROCK=http://127.0.0.1:8000          # model invocation jobs
export AWS_ACCESS_KEY_ID=stuntllm
export AWS_SECRET_ACCESS_KEY=stuntllm
export AWS_REGION=us-east-1           # TypeScript and Go
export AWS_DEFAULT_REGION=us-east-1   # Python (boto3)
```

The variables are AWS's own, described at
https://docs.aws.amazon.com/sdkref/latest/guide/feature-ss-endpoints.html

## By constructor argument

Python:

```python
import boto3

bedrock = boto3.client(
    "bedrock-runtime",
    endpoint_url="http://127.0.0.1:8000",
    region_name="us-east-1",
    aws_access_key_id="stuntllm",
    aws_secret_access_key="stuntllm",
)
```

TypeScript. The Bedrock runtime client of the JavaScript SDK speaks HTTP/2 by default, and the
mock speaks HTTP/1.1, so give it an HTTP/1.1 handler. Without one the call fails with
`ERR_HTTP2_ERROR`, and no environment variable changes that:

```ts
import { BedrockRuntimeClient } from "@aws-sdk/client-bedrock-runtime";
import { NodeHttpHandler } from "@smithy/node-http-handler";

const bedrock = new BedrockRuntimeClient({
  endpoint: "http://127.0.0.1:8000",
  requestHandler: new NodeHttpHandler(),
  region: "us-east-1",
  credentials: { accessKeyId: "stuntllm", secretAccessKey: "stuntllm" },
});
```

Go:

```go
import (
	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/credentials"
	"github.com/aws/aws-sdk-go-v2/service/bedrockruntime"
)

bedrock := bedrockruntime.New(bedrockruntime.Options{
	BaseEndpoint: aws.String("http://127.0.0.1:8000"),
	Region:       "us-east-1",
	Credentials:  credentials.NewStaticCredentialsProvider("stuntllm", "stuntllm", ""),
})
```

---

Run against the mock on 2026-12-23, `Converse` on the runtime client only: `boto3` 1.44.22,
`@aws-sdk/client-bedrock-runtime` 3.1196.0, the Go `bedrockruntime` v1.66.3.
`AWS_ENDPOINT_URL_BEDROCK` is from AWS's page above and was not run here.
