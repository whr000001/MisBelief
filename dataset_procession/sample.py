"""
This file is used to sample 200 news article instances from each category
"""
import json
import random


random.seed(20260101)  # the random seed


def main():
    articles = json.load(open('articles.json'))
    categories = json.load(open('categorical.json'))
    assert len(articles) == len(categories)
    preprocesses = {}
    for article, category in zip(articles, categories):
        if category not in preprocesses:
            preprocesses[category] = []
        preprocesses[category].append(article)
    for key, value in preprocesses.items():
        random.shuffle(value)
        name = '_'.join(key.split())
        json.dump(value[:200], open(f'datasets/{name}.json', 'w'))


if __name__ == '__main__':
    main()
