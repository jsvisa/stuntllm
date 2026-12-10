"""The Gemini `generateContent` shape: what the Gemini API and Vertex AI share.

Both APIs serve the same body for `generateContent`, `streamGenerateContent`, `countTokens` and
the two embeddings methods, and answer in the same shape; they differ in their paths and in
what only one of them serves. So the shape lives here, and the two codecs (`gemini` and
`vertex_ai`) add their own routes around it. A codec imports this library and never another
codec.

`request` reads a request, `response` builds an answer and its stream from a plan,
`embeddings` builds the embeddings answers, and `http` holds the headers and the error format.
"""
