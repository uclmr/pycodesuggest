import pickle

with open("/Users/avishkar/all_train_data.dat.part0", "rb") as f:
    data = pickle.load(f)

print(data)

