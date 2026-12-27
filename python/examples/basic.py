"""Basic example: python examples/basic.py model.sfw"""
import sys

from swiftblood import Model

path = sys.argv[1] if len(sys.argv) > 1 else "model.sfw"
model = Model(path)
print(model.inspect())
print(model.generate("Who are you?"))
print(model.chat([{"role": "user", "content": "What is 17 * 24?"}]))
for chunk in model.stream("Write a haiku about speed"):
    print(chunk, end="")
print()
print(model.stats())
model.close()
