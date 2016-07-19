import os
from glob import iglob
import hashlib
import sys

import astwalker
from normalisation import get_source_tree

train_proportion = 0.5
valid_proportion = 0.2

path = "/Volumes/SAMSUNG/pythonRepos"
# path = "/Users/avishkar/pythonRepos"
subdirectories = [os.path.join(path,o) for o in os.listdir(path) if os.path.isdir(os.path.join(path,o))]

python_files = [(directory, [y for x in os.walk(directory) for y in iglob(os.path.join(x[0], '*.py'))])
                for directory in subdirectories]


def split_files():
    train_files = []
    valid_files = []
    test_files = []

    train_split = int(len(python_files) * train_proportion)
    valid_split = train_split + int(len(python_files) * valid_proportion)
    for project in python_files[:train_split]:
        train_files.extend([f[len(path)+1:] for f in project[1]])

    for project in python_files[train_split:valid_split]:
        valid_files.extend([f[len(path)+1:] for f in project[1]])

    for project in python_files[valid_split:]:
        test_files.extend([f[len(path)+1:] for f in project[1]])

    def write_to_file(fname, lst):
        with open(os.path.join(path, fname), "w") as write_file:
            for f in lst:
                print(f, file=write_file)

    write_to_file("train_files.txt", train_files)
    write_to_file("valid_files.txt", valid_files)
    write_to_file("test_files.txt", test_files)


def corpus_stats():
    def stats(description, base_path, list_file):
        line_count = 0
        with open(os.path.join(base_path, list_file)) as l:
            files = l.readlines()
            file_count = len(files)
            for file in files:
                try:
                    f = open(os.path.join(base_path, file.strip()))
                    line_count += len(f.readlines())
                    f.close()
                except:
                    print("Skipping file %s due to %s" % (file, sys.exc_info()[0]))

        print("Statistics for %s" % description)
        print("File count: %d" % file_count)
        print("Line count: %d" % line_count)
        print("---------------------------")

    stats("Train", path, "train_files.txt")
    stats("Valid", path, "valid_files.txt")
    stats("Test", path, "test_files.txt")


def check_duplicates():
    def hashfile(path, blocksize=65536):
        afile = open(path, 'rb')
        hasher = hashlib.md5()
        buf = afile.read(blocksize)
        while len(buf) > 0:
            hasher.update(buf)
            buf = afile.read(blocksize)
        afile.close()
        return hasher.hexdigest()

    dups = {}
    for filename in python_files:
        file_hash = hashfile(filename)
        if file_hash in dups:
            dups[file_hash].append(path)
        else:
            dups[file_hash] = [path]

    results = list(filter(lambda x: len(x) > 1, dups.values()))
    if len(results) > 0:
        print('Duplicate candidates Found:')
        for result in results:
            for subresult in result:
                print('\t\t%s' % subresult)
            print('___________________')

    else:
        print('No duplicate files found.')


def count_variables():
    max_count = {}
    max_file = {}
    syntax_error_count = 0

    for pair in python_files:
        for file in pair[1]:
            try:
                source, tree = get_source_tree(file)
                walker = astwalker.ASTWalker()
                walker.walk(tree)
                counters = {}
                for scope in walker.names:
                    for typename in walker.names[scope]:
                        counters[typename] = counters.get(typename, 0) + len(walker.names[scope][typename])

                for typename in counters:
                    if counters[typename] > max_count.get(typename, 0):
                        max_count[typename] = counters[typename]
                        max_file[typename] = file
            except SyntaxError:
                syntax_error_count += 1
            except:
                print("Skipping file %s due to %s" % (file, sys.exc_info()[0]))

    print("%d syntax errors" % syntax_error_count)
    print(max_count)
    print(max_file)

if __name__ == "__main__":
    # split_files()
    # corpus_stats()
    count_variables()





