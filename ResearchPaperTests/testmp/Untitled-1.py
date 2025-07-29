l = [0,13,321,3]
print(l[0:2])
l = "a good   example"
l = l.split(" ")[::-1]
for i in range(0,len(l)):
    print(l[i].strip(), end = "")
