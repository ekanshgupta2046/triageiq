UNRELATED = [
    "What time does the cafeteria open?",
    "Can I get a parking permit for next month?",
    "I want to change my seat in the training room",
    "Please send me the holiday calendar for next year",
    "Where can I buy a new office chair?",
    "How do I apply for leave next week?",
    "Is there a gym discount for employees?",
    "I need a letter confirming my employment",
    "The coffee machine on floor 3 is broken",
    "Who is the manager of the sales team?",
]

HARD_NEGATIVES = [
    "My monitor screen keeps flickering",
    "I need a new keyboard for my desk",
    "The conference room projector will not turn on",
    "Teams meeting audio keeps cutting out",
    "My badge does not open the server room door",
    "The docking station is not charging my laptop",
    "I need access to the staging database",
    "My external hard drive is not detected",
]

FORMAL_EXPECTED = ["kb001", "kb004", "kb003", "kb013"]

FORMAL_MATCHING = [
    "Dear Support Team, I am writing to report that our VPN connection keeps dropping every few minutes, and we are unable to reach the shared network drive. This is affecting our daily work. Please help us resolve this issue as soon as possible.",
    "Dear Customer Support, I noticed that my credit card was charged twice for this month's subscription. Please review the billing records and issue a refund for the duplicate payment.",
    "Hello IT Team, I have been locked out of my account after entering the wrong password several times. Could you please unlock it or guide me through the recovery process? Thank you for your assistance.",
    "Dear Support, our office printer has stopped responding and nothing prints even though it shows as connected. We have restarted it twice without success. Kindly advise on the next steps.",
]

FORMAL_NEGATIVES = [
    "Dear Support Team, I would like to know whether the company offers a discount on gym memberships for employees. Kindly let me know the process to apply. Thank you.",
    "Hello, I am writing to request a letter confirming my employment status for a visa application. Please let me know how long it will take to receive it.",
    "Dear IT Team, the conference room projector in building B does not turn on. Please send a technician to inspect it at the earliest, as we have a client meeting tomorrow.",
]