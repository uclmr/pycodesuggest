from github3 import login, GitHub
from getpass import getpass
import pickle
import os
from git import Repo


#################################################
##########         CONFIG           #############
#################################################

outputDirectory = "/Users/avishkar/pythonRepos"
dbFile = "cloned_repos.dat"
limit = 5
githubUser = "avishkar58"
searchQuery = "neural network"

#################################################


os.chdir(outputDirectory)


class PyRepo:
    def __init__(self, name, description, clone_url):
        self.name = name
        self.description = description
        self.clone_url = clone_url

    def __str__(self):
        return self.name

    def __eq__(self, other):
        return self.clone_url == other.clone_url

    def clone(self):
        Repo.clone_from(self.clone_url, os.path.join(outputDirectory, self.name))



password = getpass('GitHub password for {0}: '.format(githubUser))
g = login(githubUser, password)

query = searchQuery + " language:python"

searchResults = g.search_repositories(query, number=limit)

repos = []
if (os.path.exists(dbFile)):
    infile = open(dbFile)
    repos = pickle.load(infile)
    infile.close()

for result in searchResults:
    repo = PyRepo(result.repository.name, result.repository.description, result.repository.clone_url)
    if (repo in repos):
        print "Skipping %s because it has already been cloned" % repo
    else:
        repo.clone()
        repos.append(repo)
        print "Cloned %s" % repo

outfile = open(dbFile, "w")
pickle.dump(repos, outfile)
outfile.close()













