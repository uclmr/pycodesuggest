import getopt
import os
import sys
import reader
from nltk.model.ngram import LaplaceNgramModel
import nltk.model.counter as model

oov_threshold = 10


def train_ngram(data_path, list_file, out_file):
    list_path = os.path.join(data_path, list_file)
    data = reader.read_data(data_path, list_path)
    # vocab = model.build_vocabulary(oov_threshold, data)
    # counter = model.count_ngrams(n, vocab, data, unk_cutoff=oov_threshold)
    # lm = LaplaceNgramModel(counter)
    # perplexity = lm.perplexity(data)
    # print("Train perplexity: %d" % perplexity)

    with open(out_file, "w") as f:
        f.writelines(" ".join(data))


def printusage():
    print("Usage: ngram -p <Data path> -l <list_file> -o <out_file>")


def main(argv):
    path = ''
    list_file = ''
    out_file = ''
    try:
        opts, args = getopt.getopt(argv, "hp:l:o:", ["path=", "list=", "outfile="])
    except getopt.GetoptError:
        printusage()
        raise

    for opt, arg in opts:
        if opt == '-h':
            printusage()
            sys.exit()
        elif opt in ("-p", "--path"):
            path = arg
        elif opt in ("-l", "--list"):
            list_file = arg
        elif opt in ('-o', "--outfile"):
            out_file = arg

    if path == '' or list_file == '' or out_file == '':
        printusage()
        sys.exit(2)

    train_ngram(path, list_file, out_file)


if __name__ == "__main__":
    main(sys.argv[1:])
