"""Amazon Titan Image Generator and Amazon Nova Canvas, through Bedrock's InvokeModel.

InvokeModel serves a different body for each family of models, and the model's id says which.
These are library modules, not codecs: the route belongs to `bedrock_invoke`, which hands the
body to the family the model id names. An image answer carries fixed files and reports no
usage: it is billed by the image, and `images` says how many.
"""
