import multiprocessing as mp
import time
import numpy as np
def main():
    timer = time.time()
    a = mp.Process(target=count)
    b = mp.Process(target=count2)
    a.start()
    b.start()
    a.join()
    b.join()
    
    if (a.is_alive() == False) and (b.is_alive() == False):
        a.terminate()
        b.terminate()
        print("finished in",time.time()-timer)
        timer = time.time()
        count()
        count2()
        
        print("finished in",time.time()-timer)
        
        
    
    
def count2():
    
    for i in range(1,2000):
        a = np.random.rand(1000,1000)
        b = np.dot(a,a)
    return b
def count():
    
    for i in range(0,1000):
        a = np.random.rand(1000,1000)
        b =np.dot(a,a)
    return b
    
    return a
if __name__ == '__main__':
    main()