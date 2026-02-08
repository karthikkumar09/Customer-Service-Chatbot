import json

data = json.load(open('data/intents.json'))
print(f'Total intents: {len(data["intents"])}')
print(f'Total patterns: {sum(len(i["patterns"]) for i in data["intents"])}')

print("\nIntents and pattern counts:")
for intent in data["intents"]:
    print(f"  {intent['tag']}: {len(intent['patterns'])} patterns")