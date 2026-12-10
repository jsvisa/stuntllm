"""Amazon Titan and Cohere embeddings, through Bedrock's InvokeModel.

InvokeModel serves a different body for each family of models, and the model's id says which.
These are library modules, not codecs: the route belongs to `bedrock_invoke`, which hands the
body to the family the model id names. Titan reports the tokens of its input; Cohere reports
vectors only.
"""
