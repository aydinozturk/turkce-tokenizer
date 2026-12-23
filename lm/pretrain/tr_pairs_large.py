"""Larger contrast set: 24–34 pairs per skill, plus a recency check for colors.

The original 72-item set (tr_pairs.py) stays unchanged for comparison across
checkpoints. This set reuses its templates with new words, so it does not
measure generalization to unseen phrasing; it only tightens the error bars.
"""

VERBS = [
    ("uyandım", "uyandın"), ("geldim", "geldin"), ("çalıştım", "çalıştın"),
    ("okudum", "okudun"), ("yazdım", "yazdın"), ("gördüm", "gördün"),
    ("bekledim", "bekledin"), ("güldüm", "güldün"), ("koştum", "koştun"),
    ("düştüm", "düştün"), ("söyledim", "söyledin"), ("anladım", "anladın"),
    ("aradım", "aradın"), ("buldum", "buldun"), ("sordum", "sordun"),
    ("dinledim", "dinledin"), ("oturdum", "oturdun"), ("yürüdüm", "yürüdün"),
    ("uyudum", "uyudun"), ("yedim", "yedin"), ("içtim", "içtin"),
    ("unuttum", "unuttun"), ("hatırladım", "hatırladın"), ("bitirdim", "bitirdin"),
    ("başladım", "başladın"), ("kazandım", "kazandın"), ("kaybettim", "kaybettin"),
    ("aldım", "aldın"), ("verdim", "verdin"), ("gittim", "gittin"),
]
STEMS = [
    "dün akşam", "geçen hafta", "bu sabah", "o gün", "tatilde", "yolda",
    "toplantıda", "derste", "maçtan sonra", "geç saatte",
]
FILLERS = [
    "mahalledeki büyük şenliğin ardından, komşuların bahçede bir araya geldiği sırada, ",
    "kış boyunca süren uzun ve yorucu çalışmaların bittiği, herkesin rahatladığı o gün, ",
    "otobüsün durakta beklediği, yağmurun da yavaş yavaş dinmeye başladığı anda, ",
]
NOUNS = [
    ("kitabım", "kitabın"), ("evim", "evin"), ("kalemim", "kalemin"),
    ("arabam", "araban"), ("çantam", "çantan"), ("kedim", "kedin"),
    ("kardeşim", "kardeşin"), ("bisikletim", "bisikletin"), ("telefonum", "telefonun"),
    ("sıram", "sıran"), ("öğretmenim", "öğretmenin"), ("masam", "masan"),
    ("defterim", "defterin"), ("odam", "odan"), ("bilgisayarım", "bilgisayarın"),
    ("saatim", "saatin"), ("gözlüğüm", "gözlüğün"), ("ceketim", "ceketin"),
    ("ayakkabım", "ayakkabın"), ("köpeğim", "köpeğin"), ("bahçem", "bahçen"),
    ("sandalyem", "sandalyen"), ("anahtarım", "anahtarın"), ("cüzdanım", "cüzdanın"),
    ("şapkam", "şapkan"), ("yastığım", "yastığın"), ("fincanım", "fincanın"),
    ("resmim", "resmin"), ("oyuncağım", "oyuncağın"), ("fotoğrafım", "fotoğrafın"),
    ("gömleğim", "gömleğin"), ("dolabım", "dolabın"),
]
PLACES = [
    ("okula", "okuldan"), ("eve", "evden"), ("parka", "parktan"), ("köye", "köyden"),
    ("ofise", "ofisten"), ("hastaneye", "hastaneden"), ("sahile", "sahilden"),
    ("bahçeye", "bahçeden"), ("markete", "marketten"), ("şehre", "şehirden"),
    ("odaya", "odadan"), ("kütüphaneye", "kütüphaneden"), ("istasyona", "istasyondan"),
    ("havalimanına", "havalimanından"), ("limana", "limandan"), ("otele", "otelden"),
    ("kampa", "kamptan"), ("stadyuma", "stadyumdan"), ("müzeye", "müzeden"),
    ("fabrikaya", "fabrikadan"), ("üniversiteye", "üniversiteden"),
    ("kasabaya", "kasabadan"), ("adaya", "adadan"), ("çiftliğe", "çiftlikten"),
    ("köprüye", "köprüden"), ("kafeye", "kafeden"), ("restorana", "restorandan"),
    ("garaja", "garajdan"), ("plaja", "plajdan"), ("sinemaya", "sinemadan"),
    ("toplantıya", "toplantıdan"), ("düğüne", "düğünden"),
]
NAMES = [
    ("Ece'nin", "Can'ın"), ("Ayşe'nin", "Mehmet'in"), ("Zeynep'in", "Emre'nin"),
    ("Elif'in", "Burak'ın"), ("Deniz'in", "Selin'in"), ("Kerem'in", "Ali'nin"),
]
OBJECTS = [
    ("kalemi", "kaleminin"), ("arabası", "arabasının"), ("şapkası", "şapkasının"),
    ("defteri", "defterinin"),
]
COLORS = [
    ("kırmızı", "mavi"), ("siyah", "beyaz"), ("yeşil", "sarı"), ("mor", "turuncu"),
    ("pembe", "gri"), ("lacivert", "bordo"),
]
CAPITALS = [
    ("Türkiye", "Ankara"), ("Fransa", "Paris"), ("İtalya", "Roma"), ("Almanya", "Berlin"),
    ("Japonya", "Tokyo"), ("İspanya", "Madrid"), ("Yunanistan", "Atina"),
    ("Portekiz", "Lizbon"), ("Avusturya", "Viyana"), ("Macaristan", "Budapeşte"),
    ("Rusya", "Moskova"), ("İngiltere", "Londra"), ("Çin", "Pekin"),
    ("Mısır", "Kahire"), ("İran", "Tahran"), ("Azerbaycan", "Bakü"),
    ("Gürcistan", "Tiflis"), ("Norveç", "Oslo"), ("İsveç", "Stockholm"),
    ("Danimarka", "Kopenhag"), ("Finlandiya", "Helsinki"), ("Belçika", "Brüksel"),
    ("Polonya", "Varşova"), ("Kanada", "Ottawa"), ("Avustralya", "Kanberra"),
    ("Güney Kore", "Seul"), ("Endonezya", "Cakarta"), ("Pakistan", "İslamabad"),
    ("Irak", "Bağdat"), ("Suriye", "Şam"), ("Ürdün", "Amman"), ("Lübnan", "Beyrut"),
    ("Suudi Arabistan", "Riyad"), ("Fas", "Rabat"), ("Kenya", "Nairobi"),
    ("Bulgaristan", "Sofya"), ("Romanya", "Bükreş"), ("Sırbistan", "Belgrad"),
    ("Hırvatistan", "Zagreb"), ("Ukrayna", "Kiev"), ("Kazakistan", "Astana"),
    ("Özbekistan", "Taşkent"), ("Kırgızistan", "Bişkek"), ("İrlanda", "Dublin"),
    ("İsviçre", "Bern"), ("Hollanda", "Amsterdam"), ("Çekya", "Prag"), ("Peru", "Lima"),
]
HARMONY = {"ı": "ınız", "i": "iniz", "u": "unuz", "ü": "ünüz"}


def plural(first, second):
    """geldim/geldin -> geldik/geldiniz."""
    vowel = [c for c in second if c in HARMONY][-1]
    return first[:-1] + "k", second + HARMONY[vowel][-2:]


def pairs():
    rows = []

    def add(tag, p, q, a, b):
        rows.append((tag, p, q, " " + a + ".", " " + b + "."))

    for i, (x, y) in enumerate(VERBS):
        stem = STEMS[i % len(STEMS)]
        add("Kişi uyumu", "Ben " + stem, "Sen " + stem, x, y)
        filler = FILLERS[i % len(FILLERS)]
        add(
            "Uzun mesafede kişi uyumu",
            "Ben " + filler + "sonunda",
            "Sen " + filler + "sonunda",
            x,
            y,
        )
        px, py = plural(x, y)
        add("Çoğul kişi uyumu", "Biz " + stem, "Siz " + stem, px, py)
    for a, b in NOUNS:
        add("İyelik", "Bu benim", "Bu senin", a, b)
    for a, b in PLACES:
        add("Hâl eki", "Sabah erkenden " + a, "Sabah erkenden " + b, "vardık", "ayrıldık")
    for i, (first, second) in enumerate(NAMES):
        for j, (obj, gen) in enumerate(OBJECTS):
            a, b = COLORS[(i + j) % len(COLORS)]

            def prompt(x, y, who):
                return f"{first} {obj} {x}, {second} {obj} {y} renkteydi. {who} {gen} rengi"

            add("Renk, ilk kişi", prompt(a, b, first), prompt(b, a, first), a, b)
            add("Renk, ikinci kişi", prompt(a, b, second), prompt(b, a, second), b, a)
    for (c1, k1), (c2, k2) in zip(CAPITALS[::2], CAPITALS[1::2]):
        add("Başkent", "Ülke: " + c1 + ". Başkent:", "Ülke: " + c2 + ". Başkent:", k1, k2)
    return rows
