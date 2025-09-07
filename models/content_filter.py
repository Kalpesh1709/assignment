class ContentFilter:
    """Rule-based content categories & age-appropriateness."""

    def __init__(self):
        self.content_rules = {
            'violence': {'keywords': ['fight','blood','weapon','kill','war','violence'],'min_age':13},
            'adult_themes': {'keywords': ['alcohol','beer','wine','drunk','smoking'],'min_age':16},
            'explicit': {'keywords': ['sex','sexual','porn','nude','explicit'],'min_age':18},
            'mild_language': {'keywords': ['damn','hell','stupid','idiot','dumb'],'min_age':10},
        }

    def check_age_appropriate(self, text: str, user_age: int):
        t = text.lower()
        categories = []
        max_age_required = 0
        for cat, rules in self.content_rules.items():
            if any(kw in t for kw in rules['keywords']):
                categories.append(cat)
                max_age_required = max(max_age_required, rules['min_age'])
        rating = self._rating_from_age(max_age_required)
        is_appropriate = user_age >= max_age_required
        return {"is_appropriate": is_appropriate, "rating": rating, "categories": categories}

    def _rating_from_age(self, min_age):
        if min_age == 0:
            return 'G'
        if min_age <=8:
            return 'PG'
        if min_age <=13:
            return 'PG-13'
        if min_age <=16:
            return 'R'
        return 'NC-17'
