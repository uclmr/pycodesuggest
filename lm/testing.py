import ast
import os
import sys
from glob import glob
import astor
import parser


def read_data(path):
    python_files = [y for x in os.walk(path) for y in glob(os.path.join(x[0], '*.py'))]
    file_count = len(python_files)
    line_count = 0

    for filename in python_files:
        try:
            f = open(filename)
            for _ in f:
                line_count += 1
            f.close()
        except:
            print("Skipping file filename due to %s" % sys.exc_info()[0])

    return file_count, line_count


def ast_test():
    '''path = "/Users/avishkar/pythonRepos/debug/test/fibonacci.py"
    with open(path, "r") as f:
        for line in f.readlines():
            parsed = parser.expr(line)
            print(parsed)'''

    tree = astor.parsefile("/Users/avishkar/pythonRepos/debug/test/fibonacci.py")
    print(astor.dump(tree))



if __name__ == "__main__":
    #path = "/Volumes/SAMSUNG/pythonRepos"
    #file_count, line_count = read_data(path)
    #print("File count: %d" % file_count)
    #print("Line count: %d" % line_count)
    ast_test()




