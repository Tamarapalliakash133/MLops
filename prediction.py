import pickle 

with open("encoders/enc1.pkl","rb") as f:
    enc1 = pickle.load(f)

with open("encoders/enc2.pkl","rb") as f1:
    enc2 = pickle.load(f1)

with open("models/ml1.pkl","rb") as f2:
    model = pickle.load(f2)

input = [[59,22890,20229,686,enc1.transform(["Employed"])[0],0]]

pred = model.predict(input)

print(enc2.inverse_transform(pred)[0])