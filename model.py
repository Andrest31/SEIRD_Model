import random
from mesa import Model, Agent
from mesa.time import RandomActivation
from mesa.datacollection import DataCollector


class PersonAgent(Agent):
    def __init__(self, unique_id, model, state: str):
        super().__init__(unique_id, model)
        self.state = state  # 'S', 'I', 'U', 'R', 'D'

    def step(self):
        # мёртвые и выздоровевшие не делают ничего
        if self.state in ("R", "D", "S"):
            return

        # 1) распространение инфекции (и I, и U заразны)
        if self.state in ("I", "U"):
            for _ in range(self.model.contacts_per_step):
                other = random.choice(self.model.schedule.agents)
                if other.state == "S":
                    if random.random() < self.model.beta:
                        # заражённый становится либо I, либо U
                        if random.random() < self.model.p_asym:
                            other.state = "U"
                        else:
                            other.state = "I"

        # 2) исход болезни: выздоровление или смерть
        if self.state == "I":
            # смерть
            if random.random() < self.model.mu_I:
                self.state = "D"
                return
            # выздоровление
            if random.random() < self.model.gamma_I:
                self.state = "R"
                return

        if self.state == "U":
            # смерть носителя (обычно почти 0)
            if random.random() < self.model.mu_U:
                self.state = "D"
                return
            # выздоровление носителя
            if random.random() < self.model.gamma_U:
                self.state = "R"
                return


class SIRUDModel(Model):
    """
    S - susceptible
    I - infected (sick)
    U - un-sick carrier (infectious but asymptomatic)
    R - recovered
    D - dead
    """
    def __init__(
        self,
        N=1000,
        beta=0.05,
        p_asym=0.30,
        gamma_I=0.02,
        gamma_U=0.02,
        mu_I=0.001,
        mu_U=0.0001,
        I0=10,
        U0=0,
        contacts=5,
        seed=42,
    ):
        super().__init__()
        random.seed(seed)

        self.N = N
        self.beta = beta
        self.p_asym = p_asym
        self.gamma_I = gamma_I
        self.gamma_U = gamma_U
        self.mu_I = mu_I
        self.mu_U = mu_U
        self.contacts_per_step = contacts

        self.schedule = RandomActivation(self)

        # создаём агентов
        for i in range(N):
            if i < I0:
                st = "I"
            elif i < I0 + U0:
                st = "U"
            else:
                st = "S"
            a = PersonAgent(i, self, st)
            self.schedule.add(a)

        # сбор статистики
        self.datacollector = DataCollector(
            model_reporters={
                "S": lambda m: sum(a.state == "S" for a in m.schedule.agents),
                "I": lambda m: sum(a.state == "I" for a in m.schedule.agents),
                "U": lambda m: sum(a.state == "U" for a in m.schedule.agents),
                "R": lambda m: sum(a.state == "R" for a in m.schedule.agents),
                "D": lambda m: sum(a.state == "D" for a in m.schedule.agents),
                # удобно иметь суммарно инфекционных:
                "INF": lambda m: sum(a.state in ("I", "U") for a in m.schedule.agents),
            }
        )

    def step(self):
        self.datacollector.collect(self)
        self.schedule.step()
