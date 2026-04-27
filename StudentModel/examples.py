"""
Ornek phishing ve guvenli e-posta metinleri.
Hem app.py (Gradio ornek listesi) hem de distill.py'da hizli smoke test icin kullanilir.
"""

PHISHING_EXAMPLES = [
    (
        "Dear Customer, your PayPal account has been temporarily limited due to "
        "suspicious activity. To restore full access, please verify your "
        "identity within 24 hours by clicking the secure link below: "
        "http://paypal-account-verify.support-team.tk/login. Failure to do so "
        "will result in permanent account suspension."
    ),
    (
        "URGENT: Your Apple ID has been used to sign in on a new device in "
        "Moscow, Russia. If this was not you, confirm your identity now: "
        "http://appleid-verify.security-check.xyz/login?session=4f9a. We will "
        "lock your account in 12 hours if no action is taken."
    ),
    (
        "Congratulations! You have been selected as the winner of the "
        "Microsoft Annual Lottery 2026. Total prize: $850,000 USD. To claim "
        "your reward please reply with your full name, address, phone number "
        "and a copy of your passport. Reference Code: MSL/2026/771."
    ),
    (
        "Hi, I'm John from the IT department. We are upgrading the Office365 "
        "system tonight. Please confirm your username and password by "
        "replying to this email so your account is not deactivated tomorrow "
        "morning. This is mandatory for all employees."
    ),
    (
        "Hello dear, I am Mrs. Sarah Williams, the wife of late Mr. James "
        "Williams. My husband left a deposit of $12.5 million USD in a bank. "
        "I want to transfer it to your account because I am dying of cancer. "
        "Please send me your bank details so I can release the funds to you."
    ),
]

LEGITIMATE_EXAMPLES = [
    (
        "Hi team, just a reminder that the weekly engineering sync is "
        "tomorrow at 10:30 in the main conference room. Agenda: Q2 roadmap, "
        "the new caching layer, and on-call rotation for May. Please add any "
        "extra topics to the shared doc by end of day. Thanks, Mert"
    ),
    (
        "Hello Emre, thank you for your application to the Senior ML Engineer "
        "position. We have reviewed your CV and would like to schedule a "
        "first technical interview next week. Could you share three time "
        "slots between Monday and Thursday? Best regards, HR Team"
    ),
    (
        "Hi, your order #84512 has been shipped and is on its way. Estimated "
        "delivery date: April 30. You can track the shipment from your "
        "account on our website. If you have any questions please reply to "
        "this email. Thanks for shopping with us."
    ),
    (
        "Dear all, please find attached the minutes from yesterday's product "
        "review meeting. Action items are highlighted in yellow with the "
        "owner and due date. Let me know if I missed anything. Have a good "
        "weekend, Selin"
    ),
    (
        "Hi Emre, just confirming our coffee on Saturday at 11. I will be at "
        "the cafe near the metro station. Looking forward to catching up "
        "after such a long time. Cheers, Kerem"
    ),
]


SINGLE_EXAMPLES = (
    [[txt] for txt in PHISHING_EXAMPLES] +
    [[txt] for txt in LEGITIMATE_EXAMPLES]
)


BATCH_EXAMPLE_TEXT = "\n---\n".join(
    PHISHING_EXAMPLES[:3] + LEGITIMATE_EXAMPLES[:3]
)
