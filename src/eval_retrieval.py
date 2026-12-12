from triageiq.retrieval.retrieve import retrieve

tests = [
    ("My VPN keeps dropping every few minutes", "kb001"),
    ("I cannot remember my password, how do I get a new one", "kb002"),
    ("Too many wrong attempts and now my account says locked", "kb003"),
    ("I think I was billed two times for the same month", "kb004"),
    ("I want my money back for an item I bought last week", "kb005"),
    ("The team folder on the network is not opening for me", "kb006"),
    ("Laptop shows connected to wifi but websites do not load", "kb007"),
    ("The program closes itself right after I open it", "kb008"),
    ("Mails I send keep bouncing and I get nothing in my inbox", "kb009"),
    ("I got a strange email asking for my bank details, what do I do", "kb010"),
    ("I changed my phone and the authenticator codes no longer work", "kb011"),
    ("My computer takes forever to start and everything lags", "kb012"),
    ("Nothing comes out when I try to print a document", "kb013"),
    ("Is the system down right now? Nobody in my office can log in", "kb014"),
    ("I need Photoshop installed for a project, who approves it", "kb015"),
]

def main():
    hits1 = 0
    hits3 = 0

    for text, expected in tests:
        ids = [r["id"] for r in retrieve(text, k=3)]
        if ids[0] == expected:
            hits1 += 1
        if expected in ids:
            hits3 += 1
        else:
            print("MISS:", text, "->", ids)

    print("hit rate@1:", hits1, "/", len(tests))
    print("hit rate@3:", hits3, "/", len(tests))


if __name__ == "__main__":
    main()