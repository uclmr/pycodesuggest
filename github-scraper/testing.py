try:
    raise(Exception)
except Exception as inst:
    print(inst)

print(inst)